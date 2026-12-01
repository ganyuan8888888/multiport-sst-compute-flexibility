"""Bounds on aggregation error and on ideal and implementable storage compensation."""
from dataclasses import replace
import numpy as np
from scipy.linalg import block_diag, lstsq
from scipy.optimize import linprog
from sampled_ports import (StorageWindow, aggregate_bound, as_real, constrained_spectrum,
                           positive_residual, real_channels)

TOL_W = 1e-9
DISPLAY_W = 1e-6                    # 0.001 mW, one published digit
GAP_FRACTION = .01                  # allowed gap to the actual actuator optimum
ZERO_SUM = np.array([[1., 1.], [-1., 1.], [0., -2.]]) / np.sqrt([2., 6.])
COMMON = np.ones(3) / np.sqrt(3.)


class CommandWindow(StorageWindow):
    """The inverter limits the commanded as well as the delivered AC modulation."""
    maximum_hz = np.inf

    def bounds(self):
        matrix, lower, upper = super().bounds()
        t = np.arange(self.samples) * self.duration / self.samples
        phase = np.exp(2j * np.pi * t[:, None] * self.frequencies)
        phasors = np.kron(phase, np.eye(3))
        commands = np.sqrt(2.) * np.c_[phasors.real, -phasors.imag]
        rows = [matrix, commands]
        lows = [lower, np.tile(-self.limit_w - self.base_power_w, len(t))]
        highs = [upper, np.tile(self.limit_w - self.base_power_w, len(t))]
        excluded = np.tile(np.repeat(self.frequencies > self.maximum_hz, 3), 2)
        if np.any(excluded):
            rows.append(np.eye(commands.shape[1])[excluded])
            lows.append(np.zeros(excluded.sum()))
            highs.append(np.zeros(excluded.sum()))
        return np.vstack(rows), np.concatenate(lows), np.concatenate(highs)


class FourHertzWindow(CommandWindow):
    maximum_hz = 4.


def frequency_bounds(g, load, enabled):
    raw, aggregate, global_bound = aggregate_bound(g, load)
    # Resolve the Gram matrix into common and zero-sum components. The common
    # quadratic term is exactly the aggregate prediction, so cancels in the error.
    response = g[:, :3]
    zero = response @ ZERO_SUM
    gram = zero.conj().T @ zero
    common_response = response @ COMMON
    amplitude = abs(COMMON @ load)
    hidden = np.linalg.norm(ZERO_SUM.T @ load)
    cross_gain = np.linalg.norm(zero.conj().T @ common_response)
    split_bound = np.linalg.eigvalsh(gram)[-1] * hidden**2 + 2 * cross_gain * amplitude * hidden
    upper = min(global_bound, split_bound)
    demand = response @ load
    full_floor = positive_residual(g, load)[0]
    if enabled:
        floor = full_floor
        # Independent rank-revealing QR calculation in real coordinates.
        a = real_channels(g[:, 3:])
        target = as_real(demand)
        command = lstsq(a, -target, lapack_driver="gelsy")[0]
        crosscheck = np.linalg.norm(target + a @ command)**2
    else:
        # The actuator has no command degrees of freedom at this frequency.
        floor = float(np.vdot(demand, demand).real)
        crosscheck = float(np.sum(np.abs(g @ np.r_[load, np.zeros(3)])**2))
    return dict(raw_W=raw, aggregate_W=aggregate, old_upper_W=global_bound, upper_W=upper,
                unrestricted_floor_W=full_floor, ideal_floor_W=floor, qr_floor_W=crosscheck)


def constrained_lower_bound(factors, demand, command, window):
    """A dual bound for the continuous hardware problem, using sampled inequalities.

    On any feasible waveform Parseval bounds the norm of RMS command phasors by
    the joint inverter rating. This also bounds the effect of LP dual residuals.
    """
    scale = max(float(np.max(np.abs(demand))), 1.)
    active = np.tile(np.repeat(window.frequencies <= window.maximum_hz, 3), 2)
    a = real_channels(block_diag(*[g[:, 3:] for g in factors]))[:, active] * scale
    d = as_real(np.concatenate([g[:, :3] @ x for g, x in zip(factors, demand)]))
    x = as_real(command.ravel())[active] / scale
    residual = d + a @ x
    value = float(residual @ residual)
    gradient = 2 * a.T @ residual
    c, lo, hi = window.bounds()
    c = c[:, active] * scale
    magnitudes = np.max(abs(c), axis=1)
    keep = magnitudes > 0
    if np.any((lo[~keep] > 0) | (hi[~keep] < 0)):
        raise ValueError("An excluded-frequency constraint is infeasible.")
    c = c[keep] / magnitudes[keep, None]
    matrix = np.vstack((c, -c))
    rhs = np.r_[hi[keep] / magnitudes[keep], -lo[keep] / magnitudes[keep]]
    cost_scale = max(float(np.linalg.norm(gradient, np.inf)), 1e-12)
    lp = linprog(gradient / cost_scale, A_ub=matrix, b_ub=rhs, bounds=(None, None), method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    multipliers = np.maximum(-lp.ineqlin.marginals * cost_scale, 0.)
    dual_residual = gradient + matrix.T @ multipliers
    radius = np.linalg.norm(window.limit_w) / scale
    lower = value - gradient @ x - rhs @ multipliers - radius * np.linalg.norm(dual_residual)
    return max(0., float(lower) - TOL_W)


def certify(case, slot, frequencies, factors, demand, window, former_loss):
    cls = FourHertzWindow if case == "Band limited" else CommandWindow
    hardware = cls(**vars(window))
    details = []
    for freq, g, x in zip(frequencies, factors, demand):
        enabled = bool(freq <= hardware.maximum_hz)
        detail = frequency_bounds(g, x, enabled)
        details.append(dict(case=case, slot=slot, frequency_Hz=freq, enabled=enabled, **detail))
    floor = sum(row["ideal_floor_W"] for row in details)
    rounds = []
    from continuous_reserve import continuous_scale
    for samples, continuous_points in ((129, 8193), (257, 32769), (513, 65537), (1025, 131073)):
        hardware = replace(hardware, samples=samples)
        command, stats = constrained_spectrum(factors, demand, hardware, continuous_points)
        feasible = stats["constrained_loss_W"]
        # The sampled optimum is a better tangent for the relaxation. The issued
        # command is scaled separately to respect continuous peaks between samples.
        radial_scale = stats["continuous_scaling"]
        tangent = command / radial_scale if radial_scale > 0 else command
        lower = max(floor, constrained_lower_bound(factors, demand, tangent, hardware))
        gap = feasible - lower
        recheck, _ = continuous_scale(hardware, command, points=continuous_points)
        rounds.append(dict(case=case, slot=slot, samples=samples, enclosure_points=continuous_points,
                           feasible_loss_W=feasible, certified_hardware_floor_W=lower,
                           duality_gap_W=gap, previous_feasible_W=former_loss, certified_scale=recheck))
        if -TOL_W <= gap <= max(DISPLAY_W, GAP_FRACTION * feasible):
            break
    for row, g, x, u in zip(details, factors, demand, command):
        row["actual_W"] = np.linalg.norm(g @ np.r_[x, u])**2
        row["command_norm_W"] = np.linalg.norm(u)
        row["disabled_command_ok"] = bool(row["enabled"] or row["command_norm_W"] <= 1e-6)
    return details, rounds
