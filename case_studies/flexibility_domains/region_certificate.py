"""Analytic enclosures for a conditional power/VAR slice of the safety domain.

Port powers are coordinates; transformer phase shifts are implicit variables.
An interval contraction first proves a local physical inverse for every demand in
a tile. Independent, outward-inflated bounds then cover winding RMS current,
device heating, the AFE capability circle, and all eigenvalues of the 12-state
closed-loop model. The external operational and recovery state is fixed per slice.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import matrix_balance, solve_continuous_lyapunov
from scipy.stats import qmc

from electrical import (B, C, CELLS, FS, KI, KP, L, R_WIND, TAUL, VDC, device,
                        exact_cycle, flow_phi)
from frontend import FeederInterface
from sampled_ports import port_derivatives, state_matrices
from thermal import RTH, TAU, RSINK, TSINK
from recovery import kernel, snapshot
from inputs import OUT

VREF = np.full(3, VDC)
GAINS = -CELLS * B / (2 * np.pi * FS)
np.fill_diagonal(GAINS, 0.)


def up(x):
    value = np.asarray(x, dtype=float)
    inflation = 64 * np.finfo(float).eps * np.maximum(1., np.abs(value)) + 2e-14
    return np.nextafter(value + inflation, np.inf)


@dataclass(frozen=True)
class ThermalMemory:
    theta: np.ndarray
    sink: float
    ambient: float = 38.

    def next_upper(self, rms, seconds, ceiling):
        a = np.exp(-seconds / TAU)
        b = np.exp(-seconds / TSINK)
        loss = device(rms, ceiling)
        pole_final = self.theta * a + loss[:, None] * RTH * (1 - a)
        target_sink = RSINK * 4 * loss.sum()
        final_sink = b * self.sink + (1 - b) * target_sink
        # Each pole evolves between its initial value and its constant-source endpoint.
        # Bounding each pole separately also covers a maximum strictly inside the window.
        upper = self.ambient + np.maximum(self.theta, pole_final).sum(axis=1)
        upper += max(self.sink, final_sink)
        return up(upper)


def history(trajectory, slot):
    theta = np.zeros((4, len(RTH)))
    sink = 0.
    a = np.exp(-300. / TAU)
    b = np.exp(-300. / TSINK)
    for t in range(slot):
        loss = device(trajectory["rms"][t], trajectory["Tj"][t])
        theta = a * theta + (1 - a) * loss[:, None] * RTH
        sink = b * sink + (1 - b) * RSINK * 4 * loss.sum()
    return ThermalMemory(theta, sink)


def phase_increment_bounds(radius):
    r = np.r_[0., radius]
    delta = r[:, None] + r[None, :]
    np.fill_diagonal(delta, 0.)
    edge = abs(GAINS) * VDC * 2 / np.pi * delta
    jac = edge[1:, 1:].copy()
    np.fill_diagonal(jac, edge[1:].sum(axis=1))
    voltage = (np.abs(GAINS) * delta)[1:, 1:]
    return up(jac), up(voltage)


@dataclass
class PhaseProof:
    phi: np.ndarray
    radius: np.ndarray
    contraction: float
    jac_radius: np.ndarray
    vjac_radius: np.ndarray


def prove_branch(power_mid, power_radius):
    phi = flow_phi(power_mid)[1:]
    current, j, _ = port_derivatives(phi, VREF)
    inv = np.linalg.inv(VDC * j)
    residual = current * VDC - power_mid
    beta = up(abs(inv @ residual) + abs(inv) @ power_radius)
    identity_error = abs(np.eye(3) - inv @ (VDC * j))
    radius = np.maximum(1e-9, 1.12 * beta)
    for _ in range(12):
        if np.max(np.abs(phi) + radius) >= 1.45:
            break
        phase = np.r_[0., phi]
        phase_rad = np.r_[0., radius]
        if np.max(abs(phase[:, None] - phase) + phase_rad[:, None] + phase_rad) >= np.pi / 2:
            break
        diff_j, diff_v = phase_increment_bounds(radius)
        slope = up(identity_error + abs(inv) @ (VDC * diff_j))
        mapped = up(beta + slope @ radius)
        scaled = float(np.max((slope @ radius) / radius))
        if np.all(mapped < radius) and scaled < 1.:
            return PhaseProof(phi, radius, scaled, diff_j, diff_v)
        radius = np.maximum(1.1 * radius, 1.12 * mapped)
    return None


def a_variation(proof, load_radius):
    dr = proof.jac_radius
    dg = proof.vjac_radius
    rad = np.zeros((12, 12))
    rad[:3, :3] = (dg + dr @ np.diag(KP)) / C[:, None]
    rad[:3, 3:6] = dr @ np.diag(KI) / C[:, None]
    rad[6:9, :3] = np.diag(load_radius / (VDC**2 * TAUL))
    return up(rad)


def lower_decay(a, rad, target):
    balanced, scaling = matrix_balance(a, permute=False)
    scales = np.diag(scaling)
    d = rad * scales[None, :] / scales[:, None]
    eig, vec = np.linalg.eig(balanced)
    residual = abs(balanced @ vec - vec * eig[None, :])
    inverse = np.linalg.inv(vec)
    # Gershgorin enclosure in the complex right-eigenvector basis.
    disk = up(abs(inverse) @ (d @ abs(vec) + residual)).sum(axis=1)
    decay = float(-np.max(eig.real + disk))
    shifted = balanced + target * np.eye(len(a))
    if decay >= target or np.max(eig.real) >= -target:
        return decay, "eigenvector disks"
    p = solve_continuous_lyapunov(shifted.T, -np.eye(len(a)))
    p = (p + p.T) * .5
    if np.linalg.eigvalsh(p)[0] <= 0:
        return decay, "eigenvector disks"
    core = shifted.T @ p + p @ shifted
    dr = abs(p) @ d
    worst = np.linalg.eigvalsh(core)[-1] + np.linalg.norm(up(dr + dr.T), ord=2)
    if worst < 0.:
        bound = target - worst / (2 * np.linalg.eigvalsh(p)[-1])
        if bound > decay:
            return float(bound), "quadratic Lyapunov inequality"
    return decay, "eigenvector disks"


@dataclass
class SliceState:
    p3: float
    storage: np.ndarray
    voltage_floor: float
    memory: ThermalMemory
    recovered: bool
    label: str
    phase_limit: float = .85
    current_limit: tuple = (38., 28., 28., 28.)
    temperature_limit: float = 88.
    minimum_decay: float = 6.
    terminal_kw_limit: float = 450.


def external_state(method, slot, hot=False, pre_event=False):
    day = dict(np.load(OUT / f"day_{method}.npz"))
    inf = np.load(OUT / "day_input.npz")["inference"]
    ok = True
    energy=day["energy"][slot]
    temperature=day["Tj"][slot,1:]
    if pre_event:
        energy=day["energy"][slot-1] if slot else np.full(3,100.)
        temperature=day["Tj"][slot-1,1:] if slot else np.full(3,38.)
    for port in range(3):
        cap, e, h, debt = snapshot(port, day["seats"][slot], energy,
                                   temperature, day["pending"][slot, port], inf[slot])
        ok &= debt <= kernel(cap)[0, e, h, 0]
    memory = history(day, slot)
    if hot:
        memory = ThermalMemory(memory.theta + np.array([2.3, 3.8, 5.9]), memory.sink + 8.)
    return SliceState((day["load"][slot, 2] - day["battery"][slot, 2]) * 1000.,
                      day["battery"][slot] * 1000., .95, memory, bool(ok),
                      f"{method}-s{slot}-" + ("heated" if hot else "recorded"))


def grid_upper(power, rms, q_abs, state):
    cap = FeederInterface()
    i_grid = cap.rated_current
    r_switch = .0157
    # Conservative current limit at the stipulated PCC lower voltage; fast window
    # checks of the switched stack are kept as a separate external validation.
    ifront_peak = i_grid * np.sqrt(2.)
    per_front = (2 * r_switch * i_grid**2 +
                 4 * device(np.array([ifront_peak]), 175., cap.carrier_hz)[0])
    ploss_afe = cap.cells * per_front + 3 * cap.series_resistance * i_grid**2
    bridge = (4 * device(rms, state.temperature_limit) + R_WIND * rms**2).sum() * CELLS
    return np.hypot(max(abs(power[0]), abs(power[1])) + bridge + ploss_afe, q_abs)


@dataclass(frozen=True)
class Tile:
    low: np.ndarray
    high: np.ndarray
    depth: int = 0

    @property
    def mid(self):
        return (self.high + self.low) * .5

    @property
    def radius(self):
        return (self.high - self.low) * .5

    def children(self, normalization):
        dim = int(np.argmax((self.high - self.low) / normalization))
        cut = self.mid[dim]
        lo = self.low.copy()
        hi = self.high.copy()
        lo[dim] = cut
        hi[dim] = cut
        return Tile(self.low.copy(), hi, self.depth + 1), Tile(lo, self.high.copy(), self.depth + 1)


def evaluate(tile, state, decay_test=lower_decay):
    failure = {"accepted": False, "status": "unresolved"}
    mid = np.r_[tile.mid[:2], state.p3]
    radius = np.r_[tile.radius[:2], 0.]
    if not state.recovered:
        return {**failure, "reason": "recovery at fixed integer state"}
    if np.max(abs(mid) + radius) > state.terminal_kw_limit * 1000 + 1e-5:
        return {**failure, "reason": "terminal rating"}
    try:
        proof = prove_branch(mid, radius)
    except (np.linalg.LinAlgError, ValueError):
        proof = None
    if proof is None or np.max(abs(proof.phi) + proof.radius) > state.phase_limit:
        return {**failure, "reason": "implicit branch"}
    rms = exact_cycle(np.r_[0., proof.phi] / (2 * np.pi), np.full(4, VDC))[1]
    ripple = up(abs(B) @ (VDC * np.r_[0., proof.radius] / (2 * np.pi * FS)))
    imax = up(rms + ripple)
    if np.any(imax > state.current_limit):
        return {**failure, "reason": "winding current"}
    thermal = state.memory.next_upper(imax, 300., state.temperature_limit)
    if np.max(thermal) > state.temperature_limit:
        return {**failure, "reason": "thermal memory"}
    p = [mid.sum() - radius.sum(), mid.sum() + radius.sum()]
    q = max(abs(tile.low[2]), abs(tile.high[2]))
    s_max = grid_upper(p, imax, q, state)
    if s_max > 1.25e6 * state.voltage_floor:
        return {**failure, "reason": "AFE current"}
    a, _ = state_matrices(mid + state.storage, state.storage, proof.phi, VREF)
    alpha, kind = decay_test(a, a_variation(proof, radius), state.minimum_decay)
    if alpha < state.minimum_decay:
        return {**failure, "reason": "stability enclosure"}
    return dict(accepted=True, status="inner", reason=kind, decay_lower=alpha,
                copper_rms_upper=float(imax.max()), Tj_upper=float(thermal.max()),
                apparent_VA_upper=float(s_max), contraction=proof.contraction)


def partition(root, state, depth):
    pending = [root]
    extent = np.maximum(root.high - root.low, 1.)
    leaves = []
    while pending:
        cell = pending.pop()
        result = evaluate(cell, state)
        if result["accepted"] or cell.depth >= depth or result["reason"] == "recovery at fixed integer state":
            leaves.append((cell, result))
        else:
            pending.extend(cell.children(extent))
    return leaves


def check_points(root, leaves, state, points):
    u = qmc.Sobol(3, scramble=True, seed=1129).random_base2(int(np.ceil(np.log2(points))))[:points]
    sample = root.low + u * (root.high - root.low)
    certified = np.zeros(len(sample), dtype=bool)
    for box, result in leaves:
        if result["accepted"]:
            certified |= np.all((sample >= box.low) & (sample <= box.high), axis=1)
    physical = []
    for pa, pb, q in sample:
        power = np.array([pa, pb, state.p3])
        ph = flow_phi(power)
        rms = exact_cycle(ph / (2 * np.pi), np.full(4, VDC))[1]
        # Independent perturb-and-solve implementation of the full continuous Jacobian.
        from electrical import BusModel
        cont = BusModel(power + state.storage, state.storage)
        criteria = (np.max(abs(ph)) <= state.phase_limit and np.all(rms <= state.current_limit)
                    and np.max(abs(power)) <= state.terminal_kw_limit * 1000.
                    and cont.alpha >= state.minimum_decay and state.recovered
                    and grid_upper([power.sum(), power.sum()], rms, abs(q), state) <= 1.25e6 * state.voltage_floor
                    and state.memory.next_upper(rms, 300., state.temperature_limit).max() <= state.temperature_limit)
        physical.append(criteria)
    physical = np.asarray(physical, dtype=bool)
    return sample, certified, physical


def study():
    rows = []
    nodes = []
    root = Tile(np.array([20000., 20000., -4.e5]), np.array([420000., 420000., 7.e5]))
    for heat in (False, True):
        cond = external_state("M4", 168, heat)
        for depth in (5, 8, 11):
            start = perf_counter()
            leaves = partition(root, cond, depth)
            seconds = perf_counter() - start
            point, inner, feasible = check_points(root, leaves, cond, 512)
            wrong = int(np.sum(inner & ~feasible))
            if wrong:
                raise ArithmeticError("A certified tile includes a ruled-out reference point.")
            mass = sum(np.prod((cell.high - cell.low) / (root.high - root.low))
                       for cell, result in leaves if result["accepted"])
            rows.append(dict(state=cond.label, depth=depth, leaves=len(leaves),
                             inner_leaves=sum(r["accepted"] for _, r in leaves),
                             certified_fraction=mass, seconds=seconds,
                             sampled=512, sampled_feasible=int(feasible.sum()),
                             sampled_certified=int(inner.sum()), false_positives=wrong))
            for tile, result in leaves:
                nodes.append(dict(state=cond.label, refinement=depth, depth=tile.depth,
                                  low_a_W=tile.low[0], low_b_W=tile.low[1], low_q_var=tile.low[2],
                                  high_a_W=tile.high[0], high_b_W=tile.high[1], high_q_var=tile.high[2],
                                  **result))
    pd.DataFrame(rows).to_csv(OUT / "certified_region_audit.csv", index=False)
    pd.DataFrame(nodes).to_csv(OUT / "certified_region_cells.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        study()
