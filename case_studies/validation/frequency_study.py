"""Benchmarks for Eq. 23–30 and the multiport loss projection.

Excitation frequency is a predeclared fundamental or harmonic of a complete test
window. The nonlinear plant is integrated against independent sinusoidal inputs.
Heldout telemetry supplies a separate spectrum, including inter-port phase.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from electrical import BusModel, R_WIND, CELLS, TAUS, VDC
from inputs import OUT
from sampled_ports import (state_matrices, HoldSystem, rms_coefficients, loss_factor,
                           aggregate_bound, positive_residual, constrained_spectrum,
                           StorageWindow)


def voltage_sweep(method, slot, frequencies=(2., 5., 12., 30., 72., 155.)):
    day = np.load(OUT / f"day_{method}.npz")
    model = BusModel(day["load"][slot] * 1e3, day["battery"][slot] * 1e3)
    a, b = state_matrices(model.p, model.s, model.phi, model.v)
    rows = []
    # All experiments use the same incremental 1 kW amplitude at each input.
    amplitude = 1000.
    for f in frequencies:
        omega = 2 * np.pi * f
        response = np.linalg.solve(1j * omega * np.eye(12) - a, b)
        for port in range(6):
            vec = np.eye(6)[port] * amplitude
            init = model.x + response[:, port].real * amplitude
            nper = 48
            ncycles = 5
            t = np.arange(ncycles * nper + 1) / (nper * f)
            sol = solve_ivp(lambda t, x: model.rhs(t, x, lambda s: vec * np.cos(omega * s)),
                            (0., t[-1]), init, t_eval=t, method="DOP853",
                            rtol=2e-9, atol=5e-10, max_step=min(.002, 1. / (f * 16)))
            if not sol.success:
                raise RuntimeError(sol.message)
            mask = np.arange((ncycles - 2) * nper, ncycles * nper)
            basis = np.exp(-1j * omega * t[mask])
            actual = 2 * ((sol.y[:3, mask] - VDC) @ basis) / (len(mask) * amplitude)
            analyt = response[:3, port]
            eliminated = model.nodal(f)[0][:, port]
            for dest in range(3):
                gain = actual[dest]
                ref = analyt[dest]
                rows.append(dict(slot=slot, f_Hz=f, input_channel=port + 1, voltage_port=dest + 1,
                                 observed_mV_per_kW=abs(gain) * 1e6,
                                 analytic_mV_per_kW=abs(ref) * 1e6,
                                 phase_time_deg=np.angle(gain, deg=True), phase_model_deg=np.angle(ref, deg=True),
                                 magnitude_error_mV_per_kW=abs(abs(gain) - abs(ref)) * 1e6,
                                 wrapped_phase_error_deg=np.angle(gain / ref, deg=True),
                                 state_nodal_abs_V_per_W=abs(ref - eliminated[dest])))
    return pd.DataFrame(rows)


def hold_checks(model, frequencies, period=.002):
    a, b = state_matrices(model.p, model.s, model.phi, model.v)
    sampled = HoldSystem.discretize(a, b, period)
    fs = 1. / period
    rows = []
    for f in frequencies:
        n = round(fs / f)
        f = fs / n
        k = np.arange(n)
        command = np.zeros((n, 6))
        command[:, 1] = 8000. * np.cos(2 * np.pi * k / n)
        wave = sampled.periodic(command)
        freq = rms_coefficients(wave[:-1])[1] / rms_coefficients(command)[1, 1]
        transfer = sampled.gain([f])[0][:, 1]
        initial = np.r_[[.2, -.1, .18], np.zeros(9)]
        direct = sampled.advance(command, initial)
        split = sampled.transient_plus_periodic(command, initial)
        rows.append(dict(f_Hz=f, periodic_end_residual=float(max(abs(wave[-1] - wave[0]))),
                         ZOH_frequency_residual=float(max(abs(freq - transfer))),
                         actual_initial_residual=float(np.max(abs(direct - split)))))
    return pd.DataFrame(rows)


def spectral_cases(model):
    f = np.array([1., 3., 7., 12.])
    sampled = HoldSystem.discretize(model.A, model.B, .002)
    gains = [loss_factor(model, hz, R_WIND, orders=63, hold=sampled) for hz in f]
    # Controlled direction experiments. The paired patterns have identical aggregate
    # phasors in every bin; they never force their internal components to match.
    s = np.array([6600., 4400., 2600., 1600.]) * np.exp(1j * np.array([.31, 1.2, -.45, .72]))
    directions = {
        "balanced": np.tile(np.ones(3) / 3, (len(f), 1)),
        "localized": np.tile([.05, .90, .05], (len(f), 1)),
        "zero sum": np.tile([1., -.65, -.35], (len(f), 1)),
        "phase skew": np.column_stack([np.exp(1j * f / 4), .35j * np.ones(len(f)),
                                       1. - np.exp(1j * f / 4) - .35j]),
    }
    rows = []
    for name, pattern in directions.items():
        load = s[:, None] * pattern
        exact = approximate = bound = rank_one_floor = full = 0.
        for g, x in zip(gains, load):
            real, agg, envelope = aggregate_bound(g, x)
            exact += real
            approximate += agg
            bound += envelope
            full += positive_residual(g, x)[0]
            rank_one = g.copy()
            rank_one[:, 4:] = 0.
            rank_one_floor += positive_residual(rank_one, x)[0]
        if abs(exact - approximate) > bound + 1e-11:
            raise ArithmeticError("The aggregate approximation exceeded its quadratic-form bound.")
        if rank_one_floor + 1e-11 < full:
            raise ArithmeticError("Removing storage channels reduced the attainable loss floor.")
        for power_cap in (2500., 15000.):
            window = StorageWindow(frequencies=f, duration=1., base_power_w=np.zeros(3),
                                   limit_w=np.full(3, power_cap), initial_kwh=np.full(3, 100.),
                                   lower_kwh=np.full(3, 35.), upper_kwh=np.full(3, 175.),
                                   ramp_w_per_s=np.full(3, 1.8e5),
                                   bandwidth_hz=1. / (2 * np.pi * TAUS))
            command, stats = constrained_spectrum(gains, load, window)
            rows.append(dict(distribution=name, storage_limit_kW=power_cap / 1000.,
                             aggregation_error_W=abs(exact - approximate), theoretical_upper_W=bound,
                             aggregate_only_W=approximate, loss_without_compensation_W=exact,
                             rank_one_floor_W=rank_one_floor, all_storage_floor_W=full,
                             max_command_rms_W=np.max(abs(command)), **stats))
    return pd.DataFrame(rows)


def run():
    day = np.load(OUT / "day_M4.npz")
    slot = int(day["alpha"].argmin())
    model = BusModel(day["load"][slot] * 1000., day["battery"][slot] * 1000.)
    hold_checks(model, [1, 4, 10, 24, 60, 100]).to_csv(OUT / "held_model_validation.csv", index=False)
    spec = spectral_cases(model)
    spec.to_csv(OUT / "spectral_bounds.csv", index=False)
    table = voltage_sweep("M4", slot)
    table.to_csv(OUT / "frequency_injections.csv", index=False)
    print(len(table), "independent input/output measurements", flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        run()
