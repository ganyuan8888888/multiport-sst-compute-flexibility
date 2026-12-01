"""Fault-dependent magnetic circuits and conversion capacity after port isolation."""
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from electrical import B, CELLS, FS, L, R_WIND, VDC, device, exact_cycle, harmonic


class WindingState(Enum):
    FREEWHEEL = "gated zero voltage"
    OPEN = "isolated and current extinguished"


@dataclass(frozen=True)
class TransferPoint:
    phase_rad: np.ndarray
    terminal_w: np.ndarray
    rms_a: np.ndarray
    losses_w: np.ndarray
    phase_margin_rad: float
    current_margin_a: float
    conservation_w: float


class IsolatedTransformer:
    def __init__(self, failed_port, kind, cells=CELLS, inductance=None):
        if failed_port not in (0, 1, 2):
            raise ValueError("Invalid low-voltage fault port.")
        self.failed = failed_port + 1
        self.active = np.delete(np.arange(1, 4), failed_port)
        self.cells = cells
        self.kind = kind
        self.volts = np.full(4, VDC)
        self.volts[self.failed] = 0.
        magnetic = L if inductance is None else np.asarray(inductance,dtype=float)
        self.inverse = B.copy() if inductance is None else np.linalg.inv(magnetic)
        if kind is WindingState.OPEN:
            keep = np.r_[0, self.active]
            self.inverse[:] = 0.
            self.inverse[np.ix_(keep, keep)] = np.linalg.inv(magnetic[np.ix_(keep, keep)])
        self.weight = (-self.cells * self.inverse * self.volts[:, None] * self.volts[None, :]
                       / (2 * np.pi * FS))
        np.fill_diagonal(self.weight, 0.)
        self.limits = np.array([38., 28., 28., 28.])

    def expand(self, small):
        phases = np.zeros(4)
        phases[self.active] = small
        return phases

    def demand(self, phase, derivative=False):
        d = phase[:, None] - phase
        if derivative:
            edge = self.weight * (1. - 2 * abs(d) / np.pi)
            return (np.diag(edge.sum(axis=1)) - edge)[np.ix_(self.active, self.active)]
        return (self.weight * d * (1. - abs(d) / np.pi)).sum(axis=1)[self.active]

    def solve(self, loads_w, temperature=65., start=None):
        if abs(loads_w[self.failed - 1]) > 1e-5:
            raise ValueError("Isolated terminal cannot deliver external power.")
        target = np.asarray(loads_w)[self.active - 1]
        seed = np.linalg.solve(self.demand(np.zeros(4), True), target) if start is None else start
        solution = root(lambda ph: self.demand(self.expand(ph)) - target, seed,
                        jac=lambda ph: self.demand(self.expand(ph), True), tol=2e-12)
        phase = self.expand(solution.x)
        mismatch = max(abs(self.demand(phase) - target))
        if not np.isfinite(mismatch) or mismatch > 3e-5 or np.max(abs(phase)) >= np.pi / 2:
            raise ValueError("Demand leaves the primary monotone power-flow branch.")
        port, current = exact_cycle(phase / (2 * np.pi), self.volts, self.inverse)
        semiconductor = self.cells * 4 * device(current, temperature)
        # Blocked winding freewheels through a static current path; its gate switching ceases.
        semiconductor[self.failed] = self.cells * 2 * .0157 * current[self.failed]**2
        loss = semiconductor + self.cells * R_WIND * current**2
        return TransferPoint(phase, self.cells * port, current, loss, .85 - max(abs(phase)),
                             float(min(self.limits - current)), float(port.sum() * self.cells))

    def cross_check(self, point, count=255):
        power, rms = harmonic(point.phase_rad / (2 * np.pi), self.volts,
                              invL=self.inverse, nh=count)
        return dict(power_max_W=float(max(abs(power * self.cells - point.terminal_w))),
                    rms_max_A=float(max(abs(rms - point.rms_a))),
                    isolated_current_A=float(point.rms_a[self.failed]))

    def radial_limit(self, direction, temperature, grid_voltage=.95, q=0.):
        ray = np.asarray(direction, dtype=float)
        if ray[self.failed - 1] or min(ray) < 0 or ray.sum() == 0:
            raise ValueError("Ray must draw from at least one healthy terminal.")
        ray = ray / ray.sum()
        low, high = 0., min(450e3 / ray[ray > 0])
        cap = grid_voltage * 1.25e6
        if self.solve(np.zeros(3), temperature).current_margin_a < 0.:
            return np.nan, "blocked-winding current at no load"
        if abs(q) >= cap:
            return 0., "AFE reactive support"
        reason = "terminal rating"
        for _ in range(32):
            middle = .5 * (low + high)
            try:
                point = self.solve(ray * middle, temperature)
            except ValueError:
                reason = "phase branch"
                high = middle
                continue
            if point.phase_margin_rad < 0:
                reason = "phase angle"
                high = middle
            elif point.current_margin_a < 0:
                reason = "winding current"
                high = middle
            elif np.hypot(middle + point.losses_w.sum(), q) > cap:
                reason = "AFE current"
                high = middle
            else:
                low = middle
        return low, reason


def fault_transfer_sweep():
    import pandas as pd
    from inputs import OUT
    rows = []
    for p in range(3):
        for kind in WindingState:
            transformer = IsolatedTransformer(p, kind)
            for side in np.linspace(.0, 1., 33):
                direction = np.zeros(3)
                direction[transformer.active - 1] = [side, 1. - side]
                for q in (0., .50e6, .90e6):
                    bound, name = transformer.radial_limit(direction, 75., .95, q)
                    pt = transformer.solve(direction * (bound if np.isfinite(bound) else 0.), 75.)
                    ck = transformer.cross_check(pt)
                    rows.append(dict(failed_port=p + 1, termination=kind.value, first_share=side,
                                     q_kvar=q / 1000, load_kW=bound / 1000,
                                     winding_peak_rms_A=max(pt.rms_a), limit=name,
                                     energy_check_W=pt.conservation_w, **ck))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "isolated_winding_boundary.csv", index=False)
    return df
