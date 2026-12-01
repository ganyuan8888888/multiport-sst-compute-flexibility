"""Four-winding clamp transient followed by zero-current electrical isolation.

The isolated-winding voltage depends on the other three bridge waveforms.
A clamped winding remains coupled until its current reaches zero. At opening,
the remaining currents and magnetic energy are continuous. The model integrates
absorber energy and checks the induced open-circuit voltage against the clamp.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import brentq

from electrical import FS, L, R_WIND, VDC, exact_cycle, flow_phi, pattern
from inputs import OUT


@dataclass(frozen=True)
class ClearingHardware:
    clamp_v: float = 980.
    device_limit_v: float = 1200.
    energy_budget_j: float = 2.5
    maximum_time_s: float = 150e-6


class MagneticInterval:
    def __init__(self, inductance, resistance):
        self.l = np.asarray(inductance)
        self.r = np.asarray(resistance)
        self.inv = np.linalg.inv(self.l)
        a = -self.inv @ np.diag(self.r)
        self.modes, self.vec = np.linalg.eig(a)
        self.left = np.linalg.inv(self.vec)

    def propagate(self, currents, voltage, duration):
        # expm1 coefficients retain significant digits even for sub-microsecond intervals.
        coeff = self.left @ (self.inv @ (voltage - self.r * currents))
        d = np.expm1(self.modes * duration) / self.modes
        return np.real_if_close(currents + self.vec @ (d * coeff)).real

    def energy_terms(self, initial, voltage, span):
        absc, weights = np.polynomial.legendre.leggauss(5)
        sampled = np.array([self.propagate(initial, voltage, .5 * span * (q + 1)) for q in absc])
        mean = .5 * span * (weights @ sampled)
        square = .5 * span * (weights @ (sampled**2))
        return voltage * mean, self.r * square

    def energy(self, state):
        return float(.5 * state @ self.l @ state)


def intervals(phase, start, stop):
    lag = phase / (2 * np.pi)
    values = [start, stop]
    for k in range(int(np.floor(start * FS)) - 1, int(np.ceil(stop * FS)) + 2):
        for x in np.r_[lag % 1., (lag + .5) % 1.]:
            t = (k + x) / FS
            if start + 2e-15 < t < stop - 2e-15:
                values.append(t)
    return np.unique(np.around(values, 15))


def clamp_then_open(power, failed, fraction, hw=ClearingHardware()):
    f = failed + 1
    keep = np.delete(np.arange(4), f)
    full = MagneticInterval(L, R_WIND)
    reduced = MagneticInterval(L[np.ix_(keep, keep)], R_WIND[keep])
    phase = flow_phi(np.asarray(power))
    vdc = np.full(4, VDC)
    _, _, k, wave, _ = exact_cycle(phase / (2 * np.pi), vdc, return_trace=True)
    i = np.array([np.interp(fraction, k, wave[:, p]) for p in range(4)])
    start = fraction / FS
    knots = intervals(phase, start, start + hw.maximum_time_s)
    saved = full.energy(i)
    clamp_j = 0.
    hot_j = 0.
    input_j = 0.
    induced = 0.
    extinction = start if abs(i[f]) < 1e-11 else None
    trace = [(0., *i, 0., 0.)]
    for left, right in zip(knots, knots[1:]):
        span = right - left
        gates = pattern(np.array([(left + right) * .5 * FS]), phase / (2 * np.pi), np.zeros(4))[0]
        voltage = gates * vdc
        if extinction is None:
            voltage[f] = -np.sign(i[f]) * hw.clamp_v
            after = full.propagate(i, voltage, span)
            crosses = after[f] * i[f] <= 0.
            use = span
            if crosses:
                use = brentq(lambda t: full.propagate(i, voltage, t)[f],
                             0., span, xtol=1e-18, rtol=1e-12)
            terminal, copper = full.energy_terms(i, voltage, use)
            clamp_j -= terminal[f]
            input_j += terminal[keep].sum()
            hot_j += copper.sum()
            i = full.propagate(i, voltage, use)
            trace.append((left + use - start, *i, voltage[f], clamp_j))
            if crosses:
                extinction = left + use
                old_energy = full.energy(i)
                i[f] = 0.
                if abs(reduced.energy(i[keep]) - old_energy) > 2e-8:
                    raise ArithmeticError("Disconnector introduced a spurious magnetic-energy jump.")
                left = extinction
            else:
                continue
        if right > left:
            span = right - left
            terminal, copper = reduced.energy_terms(i[keep], voltage[keep], span)
            input_j += terminal.sum()
            hot_j += copper.sum()
            for dt in (0., span / 2, span):
                ii = reduced.propagate(i[keep], voltage[keep], dt)
                derivative = reduced.inv @ (voltage[keep] - reduced.r * ii)
                induced = max(induced, abs(L[f, keep] @ derivative))
            i[keep] = reduced.propagate(i[keep], voltage[keep], span)
            trace.append((right - start, *i, L[f, keep] @ (
                reduced.inv @ (voltage[keep] - reduced.r * i[keep])), clamp_j))
    energy_error = input_j - hot_j - clamp_j - (full.energy(i) - saved)
    done = extinction is not None
    if abs(energy_error) > 6e-8:
        raise ArithmeticError("Clamp work and magnetic-energy balance disagree.")
    if clamp_j < -1e-10:
        raise ArithmeticError("A passive energy absorber supplied net energy.")
    return dict(failed_port=failed + 1, cycle_fraction=fraction, cleared=done,
                clearance_us=(extinction - start) * 1e6 if done else np.nan,
                absorber_J=clamp_j, max_induced_open_V=induced, balance_J=energy_error,
                passes=done and clamp_j <= hw.energy_budget_j and
                induced < min(hw.device_limit_v, hw.clamp_v)), np.array(trace)


def study():
    day = np.load(OUT / "day_M4.npz")
    rows = []
    traces = {}
    for slot in (48, 96, 144, 168, 216, 252):
        p = (day["load"][slot] - day["battery"][slot]) * 1000.
        for failed in range(3):
            for phase in (np.arange(16) + .5) / 16:
                row, trace = clamp_then_open(p, failed, phase)
                row["slot"] = slot
                rows.append(row)
                if slot == 168:
                    traces[f"port{failed + 1}_angle{int(16 * phase)}"] = trace
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rack_fault_current_clearance.csv", index=False)
    np.savez_compressed(OUT / "rack_clearance_traces.npz", **traces)
    return df


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        data = study()
    print(data.groupby("failed_port")[["clearance_us", "max_induced_open_V", "absorber_J"]].max())
