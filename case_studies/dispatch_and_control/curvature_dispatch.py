"""Continuous recourse on a fixed integer day schedule at observed spectral disturbances."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, NonlinearConstraint, minimize
from scipy.signal.windows import hann
from threadpoolctl import threadpool_limits

from dispatch import base
from electrical import BusModel, R_WIND
from impedance_kernel import NX, OUTPUT, load_native
from inputs import OUT
from mission import mission
from sampled_ports import sideband_gain


def symmetric_upper(upper):
    t = np.asarray(upper)
    return t + np.triu(t, 1).T


class SpectralRecourse:
    orders = (1, 3, 5, 7, 9)

    def __init__(self, native, conditions, initial, envelopes):
        self.value, self.first, self.second = native
        self.a = [conditions.copy() for n in self.orders]
        for a, n in zip(self.a, self.orders):
            a[13] = n
        self.origin = initial.copy()
        y = self.response(initial)
        self.weights = np.zeros(len(OUTPUT))
        self.weights[9:12] = .55 / max(y[9:12].sum(), 1e-8)
        self.weights[12:16] = .30 / max(y[12:16].sum(), 1e-8)
        self.weights[16] = .15 / max(y[16], 1e-6)
        self.weights[17:20] = .001
        self.penalty = np.r_[[.4] * 3, [.012] * 3, [.008] * 3,
                              [.001] * 6, 2., [.05] * 3, [.08] * 3]
        self.unit = np.zeros(len(OUTPUT))
        self.unit[12:16] = 1.
        self.max_dis, self.max_ch = envelopes

    def one(self, x, a):
        return np.asarray(self.value(x, a)).ravel()

    def response(self, x):
        y = self.one(x, self.a[0])
        for a in self.a[1:]:
            y[12:16] += self.one(x, a)[12:16]
        return y

    def scalar(self, x):
        delta = x - self.origin
        return float(self.weights @ self.response(x) + (self.penalty * delta) @ delta)

    def gradient(self, x):
        g = self.weights @ np.asarray(self.first(x, self.a[0]))
        for a in self.a[1:]:
            g += (self.weights * self.unit) @ np.asarray(self.first(x, a))
        return g + 2. * self.penalty * (x - self.origin)

    def hessian(self, x):
        h = symmetric_upper(self.second(x, self.a[0], self.weights))
        for a in self.a[1:]:
            h += symmetric_upper(self.second(x, a, self.weights * self.unit))
        return h + np.diag(2. * self.penalty)

    def storage_headroom(self, x):
        a = self.a[0]
        mean = a[3:6] / 1e5 + .25 * x[19:22]
        filt = np.abs(1. / (1. + 2j * np.pi * a[6] * np.array([.018, .013, .024])))
        peak2 = 2. * .25**2 * filt**2 * (x[9:12]**2 + x[12:15]**2)
        # Both signs of the converter's continuous-time sinusoid must be admissible.
        guards = [(self.max_dis - mean)**2 - peak2, (self.max_ch + mean)**2 - peak2,
                  (4. / (2 * np.pi * a[6]))**2 - peak2]
        return np.concatenate(guards)

    def storage_first(self, x):
        a = self.a[0]
        mean = a[3:6] / 1e5 + .25 * x[19:22]
        scale = 2. * .25**2 / (1. + (2. * np.pi * a[6] * np.array([.018, .013, .024]))**2)
        j = np.zeros((9, NX))
        for g in range(3):
            for i in range(3):
                row = 3 * g + i
                j[row, 9 + i] = -2. * scale[i] * x[9 + i]
                j[row, 12 + i] = -2. * scale[i] * x[12 + i]
                if g != 2:
                    sign = 1. if g else -1.
                    capacity = self.max_ch[i] if g else self.max_dis[i]
                    j[row, 19 + i] = .5 * sign * (capacity + sign * mean[i])
        return j

    def storage_second(self, x, lam):
        a = self.a[0]
        scale = 2. * .25**2 / (1. + (2 * np.pi * a[6] * np.array([.018, .013, .024]))**2)
        m = np.reshape(lam, (3, 3))
        diag = np.zeros(NX)
        diag[9:12] = -2. * scale * m.sum(axis=0)
        diag[12:15] = diag[9:12]
        diag[19:22] = .125 * m[:2].sum(axis=0)
        return np.diag(diag)

    def constraint(self, x):
        y = self.one(x, self.a[0])
        return np.r_[y[:9], self.storage_headroom(x)]

    def constraint_jacobian(self, x):
        return np.vstack([np.asarray(self.first(x, self.a[0]))[:9], self.storage_first(x)])

    def constraint_hessian(self, x, multiplier):
        w = np.zeros(len(OUTPUT))
        w[:9] = multiplier[:9]
        return symmetric_upper(self.second(x, self.a[0], w)) + self.storage_second(x, multiplier[9:])

    def solve(self, lower, upper):
        limits = NonlinearConstraint(self.constraint, np.zeros(18), np.r_[np.zeros(5), np.full(13, np.inf)],
                                     jac=self.constraint_jacobian, hess=self.constraint_hessian)
        seed = self.origin.copy()
        # AFE Q is slightly interior at initialization for the sampled PCC voltage.
        seed[15] *= .995
        solution = minimize(self.scalar, seed, method="trust-constr", jac=self.gradient, hess=self.hessian,
                            constraints=[limits], bounds=Bounds(lower, upper),
                            options={"maxiter": 850, "gtol": 8e-6, "xtol": 2e-10,
                                     "barrier_tol": 2e-9, "initial_tr_radius": .20})
        if solution.constr_violation > 1e-7:
            solution = minimize(self.scalar, solution.x, method="trust-constr",
                                jac=self.gradient, hess=self.hessian, constraints=[limits],
                                bounds=Bounds(lower, upper),
                                options={"maxiter": 900, "gtol": 8.e-8, "xtol": 1.e-10,
                                         "initial_barrier_parameter": 2.e-6,
                                         "initial_barrier_tolerance": 2.e-6,
                                         "initial_tr_radius": .01})
        y = self.constraint(solution.x)
        residual = max(np.abs(y[:5]).max(), max(-np.min(y[5:]), 0.),
                       np.max(lower - solution.x), np.max(solution.x - upper))
        if residual > 2e-7 or not np.isfinite(solution.fun) or solution.optimality > 5e-5:
            raise RuntimeError(f"Uncertified local optimizer exit: {solution.message}; "
                               f"residual={residual}; stationarity={solution.optimality}")
        return solution, residual


def independent_checks(model, x, phasor):
    native_y = model.response(x)
    a = model.a[0]
    physics = BusModel(a[:3], a[3:6])
    independent_v = physics.fr(a[6])[:, :3] @ phasor
    h = sideband_gain(physics, a[6], orders=max(model.orders))[:, :3] @ phasor
    loss_w = 45. * R_WIND * (abs(h.reshape(-1, 4))**2).sum(axis=0)
    check_v = np.max(abs(native_y[9:12] - abs(independent_v)**2))
    check_loss = np.max(abs(native_y[12:16] - loss_w))
    # Fixed, nonaxis-aligned test direction inside the local phase-law branch.
    rng = np.random.default_rng(1203)
    direction = rng.normal(size=NX)
    direction /= np.linalg.norm(direction)
    step = 3e-6
    numerical = (model.gradient(x + step * direction) - model.gradient(x - step * direction)) / (2 * step)
    analytical = model.hessian(x) @ direction
    hessian_error = np.linalg.norm(numerical - analytical) / max(np.linalg.norm(analytical), 1e-8)
    jcheck = (model.constraint(x + step * direction) - model.constraint(x - step * direction)) / (2 * step)
    jac_error = np.max(abs(jcheck - model.constraint_jacobian(x) @ direction))
    if max(check_v, check_loss, hessian_error, jac_error) > 5e-6:
        raise ArithmeticError(f"Differentiation or independent phasor check failed: "
                              f"{check_v} {check_loss} {hessian_error} {jac_error}")
    return check_v, check_loss, hessian_error, jac_error


def local_conditions(day, slot, frequency, phasor, active):
    p = day["load"][slot] * 1000.
    battery = day["battery"][slot] * 1000.
    v_pcc = day["v"][slot, int(day["node"]) - 1]
    a = np.r_[p, battery, frequency, phasor.real, phasor.imag, 1., .32, v_pcc,
              day["loss"][slot].sum() * 1000., active * 1000.]
    x = np.zeros(NX)
    x[:3] = day["phase"][slot, 1:]
    x[15] = day["q"][slot] / 1000.
    lo = np.r_[[-.7] * 3, [-.40] * 3, [-.9] * 3, [-2.] * 6, -1.3, [-1.] * 3, [-1.] * 3]
    hi = -lo
    # The recourse window preserves integer job placement. These are short-window
    # fractions of two server-equivalents in a preemptible activity pool with no
    # cross-hardware admission credit. All ports are accounted on equal normalized work.
    seats = day["seats"][slot]
    lo[16:19] = -np.minimum(1., seats / 2.)
    hi[16:19] = np.minimum(1., (24. - seats) / 2.)
    e = day["energy"][max(0, slot - 1)]
    # Symmetric nameplate and an energy guard valid for every instant of a
    # 20.46 s action window. Separate efficiencies bound both signed flows.
    horizon = 1023 * .02
    eta = np.sqrt(.85)
    max_dis = np.clip((e - 43.) * 3600. * eta / (horizon * 100.), 0., 1.)
    max_ch = np.clip((178. - e) * 3600. / (eta * horizon * 100.), 0., 1.)
    lo[19:22] = np.maximum(lo[19:22], (-1e5 * max_ch - battery) / 25000.)
    hi[19:22] = np.minimum(hi[19:22], (1e5 * max_dis - battery) / 25000.)
    return a, x, lo, hi, (max_dis, max_ch)


def run():
    native = load_native()
    _, _, _, active = base()
    records = []
    controls = []
    selected = {48, 96, 168, 216}
    bands = [(.25, 1.5), (1.5, 4.5), (4.5, 10.)]
    for day, slot, wave in mission("M4"):
        if slot not in selected:
            continue
        n = wave.shape[1]
        window = hann(n, sym=False)
        coeff = np.sqrt(2.) * np.fft.rfft(wave * 1000. * window, axis=1) / window.sum()
        freq = np.fft.rfftfreq(n, .02)
        for low, high in bands:
            ix = np.flatnonzero((freq >= low) & (freq < high))
            k = ix[np.argmax((abs(coeff[:, ix])**2).sum(axis=0))]
            z = coeff[:, k]
            conditions, initial, lo, hi, envelopes = local_conditions(day, slot, freq[k], z, active)
            model = SpectralRecourse(native, conditions, initial, envelopes)
            checks = independent_checks(model, initial, z)
            result, residual = model.solve(lo, hi)
            before = model.response(initial)
            after = model.response(result.x)
            records.append(dict(slot=slot, band_low=low, band_high=high, frequency_Hz=freq[k],
                                baseline_objective=model.scalar(initial), objective=result.fun,
                                voltage_before_V=np.sqrt(before[9:12].sum()),
                                voltage_after_V=np.sqrt(after[9:12].sum()),
                                copper_before_W=before[12:16].sum(), copper_after_W=after[12:16].sum(),
                                normalized_grid_before=before[16], normalized_grid_after=after[16],
                                minimum_minor=np.min(after[6:9]), feasibility=residual,
                                stationarity=result.optimality, solver_exit=int(result.status), solver_success=bool(result.success), iterations=result.niter,
                                voltage_oracle_V2=checks[0], loss_oracle_W=checks[1],
                                relative_hessian_error=checks[2], jacobian_direction_error=checks[3]))
            controls.append(result.x)
            print(slot, low, freq[k], result.niter, residual, result.fun, flush=True)
    if len(records) != len(selected) * len(bands):
        raise RuntimeError("Not all predetermined operating windows were simulated.")
    pd.DataFrame(records).to_csv(OUT / "spectral_local_recourse.csv", index=False)
    np.savez_compressed(OUT / "spectral_local_controls.npz", values=controls, slots=sorted(selected))


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
