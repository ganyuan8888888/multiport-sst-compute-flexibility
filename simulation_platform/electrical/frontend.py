"""Cascaded H-bridge grid interface, operating points and sampled controllers.

Positive power enters the transformer from the feeder. Positive reactive support is
injected into the feeder. The three-wire star has a floating neutral. Each phase
has its own series stack of floating capacitors. Secondary windings feed common
low-voltage buses. SI units are used at every interface.
"""
from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np

from electrical import C, KP, KI, L, R_WIND, VDC, flow_phi, exact_cycle


@dataclass(frozen=True)
class FeederInterface:
    line_voltage: float = 12660.
    frequency: float = 60.
    rated_va: float = 1.25e6
    series_inductance: float = 4.8e-3
    series_resistance: float = .115
    cells_per_phase: int = 15
    nominal_link: float = 800.
    link_capacitance: float = 3.8e-3
    carrier_hz: float = 2000.
    link_hz: float = 20000.
    controller_hz: float = 20000.
    dead_time: float = 120e-9
    maximum_modulation: float = .97
    grid_loop_hz: float = 245.
    energy_loop_hz: float = 3.8
    balancing_pole: float = 24.
    pll_hz: float = 18.
    junction_temperature: float = 56.

    @property
    def cells(self):
        return 3 * self.cells_per_phase

    @property
    def rated_current(self):
        return self.rated_va / (np.sqrt(3) * self.line_voltage)

    @property
    def grid_peak(self):
        return np.sqrt(2 / 3) * self.line_voltage

    def validate(self):
        if self.cells_per_phase * self.nominal_link * self.maximum_modulation < self.grid_peak:
            raise ValueError("The series cell stack cannot synthesize the phase voltage.")
        if self.dead_time < 0. or self.dead_time >= .25 / self.link_hz:
            raise ValueError("Dead time is outside the allowed carrier interval.")
        if self.controller_hz < 15 * self.grid_loop_hz:
            raise ValueError("The grid-loop design requires a higher sampling frequency.")
        if min(self.series_inductance, self.link_capacitance) <= 0.:
            raise ValueError("Magnetic and capacitive energy coefficients must be positive.")


@dataclass(frozen=True)
class VoltageQuality:
    rms_pu: float = 1.
    negative_sequence: float = .0
    fifth_harmonic: float = .0
    seventh_harmonic: float = .0
    initial_angle: float = .0
    frequency_offset: float = .0
    sag_start: float = np.inf
    sag_end: float = np.inf
    sag_depth: tuple = (0., 0., 0.)

    def packed(self):
        sag = np.asarray(self.sag_depth, dtype=float)
        if len(sag) != 3 or np.any(sag < 0.) or np.any(sag >= 1.):
            raise ValueError("One residual source voltage is required on each phase.")
        if not 0 < self.rms_pu < 1.5 or self.sag_end < self.sag_start:
            raise ValueError("Invalid grid-voltage condition.")
        return np.r_[self.rms_pu, self.negative_sequence, self.fifth_harmonic,
                     self.seventh_harmonic, self.initial_angle, self.frequency_offset,
                     self.sag_start, self.sag_end, sag]


@dataclass(frozen=True)
class CellTolerance:
    seed: int = 1129
    leakage_fraction: float = .035
    magnetizing_fraction: float = .025
    copper_fraction: float = .04
    capacitor_fraction: float = .055
    oscillator_ppm: float = 0.
    phase_trim: float = .0


@dataclass
class CellBank:
    capacitance: np.ndarray
    inductance: np.ndarray
    inverse: np.ndarray
    copper: np.ndarray
    switches: np.ndarray
    bridge_origin: np.ndarray
    phase_carrier: np.ndarray
    clock_rate: np.ndarray


def cell_bank(interface, tolerance):
    interface.validate()
    rng = np.random.default_rng(tolerance.seed)
    count = interface.cells

    def factor(radius, shape):
        if radius < 0. or radius >= 1.:
            raise ValueError("Component deviations must lie between zero and one.")
        return 1. + rng.uniform(-radius, radius, size=shape)

    common = L[0, 1]
    leakage = (L.diagonal() - common)[None, :] * factor(tolerance.leakage_fraction, (count, 4))
    lm = common * factor(tolerance.magnetizing_fraction, count)
    magnetics = np.broadcast_to(lm[:, None, None], (count, 4, 4)).copy()
    magnetics[:, np.arange(4), np.arange(4)] += leakage
    if np.min(np.linalg.eigvalsh(magnetics)) <= 0.:
        raise ValueError("The winding energy form must be positive definite.")
    copper = R_WIND[None, :] * factor(tolerance.copper_fraction, (count, 4))
    capacitance = interface.link_capacitance * factor(tolerance.capacitor_fraction, count)
    rds = np.interp(interface.junction_temperature, [25., 75., 125., 175.],
                    [.008, .0098, .0124, .0157])
    switches = np.full((count, 4), rds)
    clock_rate = 1. + rng.uniform(-1., 1., count) * tolerance.oscillator_ppm * 1e-6
    phase_carrier = np.tile(np.arange(interface.cells_per_phase), 3) / (2 * interface.cells_per_phase)
    winding_carrier = np.mod(np.arange(count) / count + rng.uniform(
        -tolerance.phase_trim, tolerance.phase_trim, count), 1.)
    return CellBank(capacitance, magnetics, np.linalg.inv(magnetics), copper,
                    switches, winding_carrier, phase_carrier, clock_rate)


def basis(angle):
    phase = angle - 2 * np.pi * np.arange(3) / 3
    return np.cos(phase), np.sin(phase)


def pq_current(active_w, support_var, v_peak, angle):
    c, s = basis(angle)
    return 2. / (3 * v_peak) * (active_w * c - support_var * s)


def measured_power(voltage, current, angle):
    c, s = basis(angle)
    vd, vs = 2 / 3 * np.array([voltage @ c, voltage @ s])
    id_, iq = 2 / 3 * np.array([current @ c, current @ s])
    active = 1.5 * (vd * id_ + vs * iq)
    support = 1.5 * (vs * id_ - vd * iq)
    return active, support


def voltage_allocation(target, volts, correction, limit):
    """Project desired cell voltages onto bounded intervals with a fixed sum."""
    upper = limit * volts
    desired = np.clip(target, -upper.sum(), upper.sum())
    v = volts * desired / volts.sum() + correction
    v -= (v.sum() - desired) / len(v)
    if np.all(np.abs(v) <= upper):
        return v / volts, desired
    low = np.min(-upper - v)
    high = np.max(upper - v)
    for _ in range(45):
        bias = (low + high) / 2
        value = np.clip(v + bias, -upper, upper).sum()
        if value > desired:
            high = bias
        else:
            low = bias
    return np.clip(v + (low + high) / 2, -upper, upper) / volts, desired


class GridController:
    def __init__(self, interface, bank, source):
        self.iface = interface
        self.bank = bank
        self.theta = source.initial_angle
        self.omega = 2 * np.pi * interface.frequency
        self.pll_int = 0.
        self.grid_int = np.zeros(3)
        self.energy_int = 0.
        self.energy_filter = 0.
        self.phase_energy_filter = np.zeros(3)
        self.cell_energy_filter = np.zeros(interface.cells)
        self.p_bias = 0.

    def step(self, grid, line_current, cell_voltage, load_w, support_var, dt):
        cfg = self.iface
        n = cfg.cells_per_phase
        c, s = basis(self.theta)
        vd = 2 / 3 * grid @ c
        vq = -2 / 3 * grid @ s
        vbase = max(.55 * cfg.grid_peak, vd)
        pll_err = np.clip(vq / vbase, -.6, .6)
        pll_band = 2 * np.pi * cfg.pll_hz
        self.pll_int = np.clip(self.pll_int + dt * pll_band**2 * pll_err, -35., 35.)
        omega = self.omega + np.sqrt(2.) * pll_band * pll_err + self.pll_int

        err = .5 * self.bank.capacitance * (cfg.nominal_link**2 - cell_voltage**2)
        e_filter = -np.expm1(-dt * 2 * np.pi * 12.)
        self.cell_energy_filter += e_filter * (err - self.cell_energy_filter)
        phase_err = self.cell_energy_filter.reshape(3, n).sum(axis=1)
        e_sum = phase_err.sum()
        ew = 2 * np.pi * cfg.energy_loop_hz
        p_control = np.sqrt(2.) * ew * e_sum + self.energy_int
        s_current = cfg.rated_va * vbase / cfg.grid_peak
        p_demand = np.clip(load_w + p_control, -s_current, s_current)
        q_limit = np.sqrt(max(0., s_current**2 - p_demand**2))
        q_cmd = np.clip(support_var, -q_limit, q_limit)
        self.energy_int += dt * (ew**2 * e_sum + ew * (p_demand - load_w - p_control))
        iref = 2 / (3 * vbase) * (p_demand * c - q_cmd * s)
        di = -omega * 2 / (3 * vbase) * (p_demand * s + q_cmd * c)
        error = line_current - iref
        w = 2 * np.pi * cfg.grid_loop_hz
        target = (grid - cfg.series_resistance * iref - cfg.series_inductance * di +
                  cfg.series_inductance * w * error + self.grid_int)
        target -= target.mean()
        self.grid_int += dt * cfg.series_resistance * w * error

        current_scale = max(line_current @ line_current, .04 * cfg.rated_current**2)
        zero = cfg.balancing_pole * ((phase_err - phase_err.mean()) @ line_current) / current_scale
        modu = np.empty(cfg.cells)
        for phase in range(3):
            ix = slice(phase * n, (phase + 1) * n)
            cell_err = self.cell_energy_filter[ix] - self.cell_energy_filter[ix].mean()
            correct = cfg.balancing_pole * cell_err * line_current[phase] / max(
                .25 * cfg.rated_current**2, current_scale / 3)
            requested = target[phase] + zero
            modu[ix], realized = voltage_allocation(requested, cell_voltage[ix], correct,
                                                    cfg.maximum_modulation)
            self.grid_int[phase] += dt * w * (realized - requested)
        self.grid_int -= self.grid_int.mean()
        self.theta = (self.theta + omega * dt) % (2 * np.pi)
        return modu, np.array([p_demand, q_cmd, omega, e_sum, zero])


class PortController:
    def __init__(self, setpoint_power, storage, interface):
        self.feedforward = flow_phi(setpoint_power - storage, cells=interface.cells)[1:]
        self.integral = np.zeros(3)
        self.pending = self.feedforward.copy()
        self.current = self.feedforward.copy()

    def step(self, voltage, dt, isolated):
        error = VDC - voltage
        raw = self.feedforward + KP * error + KI * self.integral
        safe = np.clip(raw, -.90, .90)
        self.integral += dt * (error + (safe - raw) / KP)
        self.current = self.pending.copy()
        self.pending = safe
        self.pending[isolated] = 0.
        return np.r_[0., self.current]


def periodic_start(bank, phase, vcell, buses, frequency, instant=0.):
    current = np.empty((len(vcell), 4))
    for j, vc in enumerate(vcell):
        volts = np.r_[vc, buses]
        _, _, knots, winding, _ = exact_cycle(phase / (2 * np.pi), volts, bank.inverse[j],
                                              frequency * bank.clock_rate[j], return_trace=True)
        t = (bank.bridge_origin[j] + instant * frequency * bank.clock_rate[j]) % 1.
        for p in range(4):
            current[j, p] = np.interp(t, knots, winding[:, p])
    return current
