"""Continuous-time feasibility of a finite Fourier storage command.

For an equispaced evaluation grid every physical instant lies within half a step
of a checked instant. Absolute Fourier derivative sums bound the missed peak for
power, slew and energy. Positive homogeneous dispatch permits an analytic radial
repair about the feasible zero fast command. The corrected waveform is exported.
"""
import numpy as np


def bound_maximum(signal, derivative_bound, dt):
    return np.max(signal, axis=0) + np.asarray(derivative_bound) * dt / 2


def energy_rate(base, t, lower, upper):
    return (lower[None, :] - base, upper[None, :] - base)


def continuous_scale(window, command, points=2049):
    f = np.asarray(window.frequencies)
    t = np.linspace(0., window.duration, points)
    dt = t[1] - t[0]
    w = 2 * np.pi * f[:, None]
    b = np.asarray(window.bandwidth_hz)
    h = 1. / (1. + 1j * f[:, None] / b[None, :])
    actual = command * h
    phase = np.exp(2j * np.pi * t[:, None] * f)
    sqrt2 = np.sqrt(2)
    p = sqrt2 * (phase @ actual).real
    cmd = sqrt2 * (phase @ command).real
    derivative = sqrt2 * (phase @ (1j * w * actual)).real
    energy = -sqrt2 * ((phase - 1.) @ (actual / (1j * w))).real / 3.6e6
    nominal_e = window.initial_kwh[None, :] - t[:, None] * window.base_power_w / 3.6e6
    if (np.min(nominal_e - window.lower_kwh) < -1e-10 or
            np.min(window.upper_kwh - nominal_e) < -1e-10 or
            np.min(window.limit_w - abs(window.base_power_w)) < -1e-8):
        raise ValueError("The nominal battery trajectory is already infeasible.")
    d_power = sqrt2 * np.sum(w * abs(actual), axis=0)
    d_command = sqrt2 * np.sum(w * abs(command), axis=0)
    d_slew = sqrt2 * np.sum(w**2 * abs(actual), axis=0)
    d_energy = sqrt2 * np.sum(abs(actual), axis=0) / 3.6e6
    factor = 1.
    active = "none"
    for variable, wave, margin, derivative_limit in (
        ("discharge power", p, window.limit_w - window.base_power_w, d_power),
        ("charge power", -p, window.limit_w + window.base_power_w, d_power),
        ("discharge command", cmd, window.limit_w - window.base_power_w, d_command),
        ("charge command", -cmd, window.limit_w + window.base_power_w, d_command),
        ("positive slew", derivative, window.ramp_w_per_s, d_slew),
        ("negative slew", -derivative, window.ramp_w_per_s, d_slew),
        ("upper energy", energy, np.min(window.upper_kwh - nominal_e, axis=0), d_energy),
        ("lower energy", -energy, np.min(nominal_e - window.lower_kwh, axis=0), d_energy),
    ):
        maximum = bound_maximum(wave, derivative_limit, dt)
        use = maximum > 1e-14
        if np.any(use):
            ratio = np.min(margin[use] / maximum[use])
            if ratio < factor:
                active = variable
                factor = float(ratio)
    return max(0., min(1., factor * (1. - 1e-12))), active
