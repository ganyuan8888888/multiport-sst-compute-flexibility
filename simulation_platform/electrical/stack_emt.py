"""Carrier-resolved three-phase, three-wire 45-cell EMT replay.

A grid bridge and a four-winding isolated converter live in every floating cell.
The inductor matrix is solved separately for every transformer. Each low-voltage
bus has one shared capacitor, electronic load and storage-current regulator.
Switching transitions include polarity-dependent diode clamping in the gate
blanking interval. Input energy, device heat, useful load and stored energy are
integrated with the same midpoint rule. Design-level semiconductor on-resistance
and switching-energy curves retain the measurement limits of the supplied data.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

from electrical import C, TAUL, TAUS, VDC
from frontend import (FeederInterface, VoltageQuality, CellTolerance, cell_bank,
                      GridController, PortController, periodic_start, pq_current)

from numba import njit


@njit(cache=True)
def high_integral(phase, width):
    cycles = np.floor(phase)
    return cycles * width + min(phase - cycles, width)


@njit(cache=True)
def high_fraction(start, step, on_edge, off_edge, dead, clamp_high):
    leading = on_edge if clamp_high else on_edge + dead
    trailing = off_edge + dead if clamp_high else off_edge
    width = min(1., max(0., trailing - leading))
    a = start - leading
    return min(1., max(0., (high_integral(a + step, width) - high_integral(a, width)) / step))


@njit(cache=True)
def grid_wave(time, peak, frequency, source, output):
    ang = 2 * np.pi * (frequency + source[5]) * time + source[4]
    in_sag = source[6] <= time < source[7]
    total = 0.
    for phase in range(3):
        offset = 2 * np.pi * phase / 3
        val = np.cos(ang - offset)
        val += source[1] * np.cos(ang + offset)
        val += source[2] * np.cos(5 * (ang - offset))
        val += source[3] * np.cos(7 * (ang - offset))
        if in_sag:
            val *= 1. - source[8 + phase]
        output[phase] = peak * source[0] * val
        total += output[phase]
    for phase in range(3):
        output[phase] -= total / 3


@njit(cache=True)
def switch_energy(abs_i, volts, temp):
    if abs_i < 25.:
        mj = .52 + .50 * abs_i / 25.
    elif abs_i < 75.:
        mj = 1.02 + (abs_i - 25.) / 50.
    elif abs_i < 150.:
        mj = 2.02 + (abs_i - 75.) * 1.35 / 75.
    elif abs_i < 225.:
        mj = 3.37 + (abs_i - 150.) * 1.69 / 75.
    elif abs_i <= 300.:
        mj = 5.06 + (abs_i - 225.) * 1.89 / 75.
    else:
        raise ValueError("Switch current exceeds the model's tabulated range.")
    return mj * 1e-3 * volts / 600. * (1. + .0011 * (temp - 25.))


@njit(cache=True)
def legs(time, dt, mod, lag, bank_phase, carrier, rate, igrid, winding,
         blocked, fs_grid, fs_winding, dead, front, bridge):
    cells = len(mod)
    per_phase = cells // 3
    for j in range(cells):
        k = j // per_phase
        ch = fs_grid * time + carrier[j]
        m = mod[j]
        up = high_fraction(ch, fs_grid * dt, .25 * (1. - m), .25 * (3. + m),
                           dead * fs_grid, igrid[k] > 0.)
        down = high_fraction(ch, fs_grid * dt, .25 * (1. + m), .25 * (3. - m),
                             dead * fs_grid, igrid[k] < 0.)
        front[j] = up - down
        freq = rate[j] * fs_winding
        for port in range(4):
            if port > 0 and blocked[port - 1]:
                bridge[j, port] = 0.
                continue
            ch = time * freq + bank_phase[j] - lag[port]
            is_negative = winding[j, port] < 0.
            up = high_fraction(ch, freq * dt, 0., .5, dead * freq, is_negative)
            down = high_fraction(ch, freq * dt, .5, 1., dead * freq, not is_negative)
            bridge[j, port] = up - down


@njit(cache=True)
def derivatives(ig, vc, iw, vb, il, ib, front, bridge, grid, load, bess, blocked,
                lgrid, rgrid, inverse, rwind, ron, ccell, cbus, tau_load, tau_bess,
                fs_grid, fs_winding, temp, di, dv, dw, db, dl, ds, ledger):
    phases = 3
    count = len(vc)
    n = count // phases
    ledger[:] = 0.
    for k in range(phases):
        di[k] = grid[k] - rgrid * ig[k]
        db[k] = -il[k] + ib[k]
        pl = 0. if blocked[k] else load[k]
        pb = 0. if blocked[k] else bess[k]
        dl[k] = (pl / vb[k] - il[k]) / tau_load[k]
        ds[k] = (pb / vb[k] - ib[k]) / tau_bess[k]
        ledger[0] += grid[k] * ig[k]
        ledger[1] += vb[k] * il[k]
        ledger[2] += vb[k] * ib[k]
        ledger[3] += ig[k]**2 * rgrid
    voltage = np.empty(4)
    for j in range(count):
        k = j // n
        rf = 2. * ron[j, 0]
        conduction = rf * ig[k]**2
        switching = 4. * fs_grid * switch_energy(abs(ig[k]), vc[j], temp)
        ledger[4] += conduction
        ledger[5] += switching
        di[k] -= front[j] * vc[j] + rf * ig[k]
        dv[j] = front[j] * ig[k] - bridge[j, 0] * iw[j, 0] - switching / vc[j]
        for port in range(4):
            vr = vc[j] if port == 0 else vb[port - 1]
            amp = iw[j, port]
            voltage[port] = bridge[j, port] * vr - (rwind[j, port] + 2. * ron[j, port]) * amp
            ledger[6] += rwind[j, port] * amp**2
            ledger[7] += 2. * ron[j, port] * amp**2
            sw = 4. * fs_winding * switch_energy(abs(amp), vr, temp)
            if port > 0 and blocked[port - 1]:
                sw = 0.
            ledger[8] += sw
            if port == 0:
                dv[j] -= sw / vc[j]
            else:
                db[port - 1] -= bridge[j, port] * amp + sw / vb[port - 1]
        dv[j] /= ccell[j]
        for port in range(4):
            dw[j, port] = 0.
            for q in range(4):
                dw[j, port] += inverse[j, port, q] * voltage[q]
    neutral = (di[0] + di[1] + di[2]) / 3
    for k in range(phases):
        di[k] = (di[k] - neutral) / lgrid
        db[k] /= cbus[k]


@njit(cache=True)
def block(time0, dt, steps, ig, vc, iw, vb, il, ib, mod, lag, origin, carrier,
          rate, blocked, target_p, target_b, para, source, inv, copper, ron,
          ccell, cbus, tl, tb, energy):
    peak, frequency, lgrid, rgrid, fg, fw, dead, temp = para
    front = np.empty_like(vc)
    bridge = np.empty_like(iw)
    grid = np.empty(3)
    di = np.empty(3)
    dv = np.empty_like(vc)
    dw = np.empty_like(iw)
    db = np.empty(3)
    dl = np.empty(3)
    ds = np.empty(3)
    ledger = np.empty(9)
    isum = np.zeros_like(iw)
    extremum = np.zeros_like(iw)
    grid_i2 = np.zeros(3)
    bus_max = vb.copy()
    bus_min = vb.copy()
    for index in range(steps):
        start = time0 + dt * index
        grid_wave(start + .5 * dt, peak, frequency, source, grid)
        legs(start, dt, mod, lag, origin, carrier, rate, ig, iw, blocked, fg, fw,
             dead, front, bridge)
        derivatives(ig, vc, iw, vb, il, ib, front, bridge, grid, target_p, target_b,
                    blocked, lgrid, rgrid, inv, copper, ron, ccell, cbus, tl, tb,
                    fg, fw, temp, di, dv, dw, db, dl, ds, ledger)
        mi = ig + .5 * dt * di
        mv = vc + .5 * dt * dv
        mw = iw + .5 * dt * dw
        mb = vb + .5 * dt * db
        ml = il + .5 * dt * dl
        ms = ib + .5 * dt * ds
        derivatives(mi, mv, mw, mb, ml, ms, front, bridge, grid, target_p, target_b,
                    blocked, lgrid, rgrid, inv, copper, ron, ccell, cbus, tl, tb,
                    fg, fw, temp, di, dv, dw, db, dl, ds, ledger)
        ig += dt * di
        vc += dt * dv
        iw += dt * dw
        vb += dt * db
        il += dt * dl
        ib += dt * ds
        energy += dt * ledger
        isum += mw * mw / steps
        extremum = np.maximum(extremum, np.abs(iw))
        grid_i2 += mi * mi / steps
        bus_max = np.maximum(bus_max, vb)
        bus_min = np.minimum(bus_min, vb)
        if np.min(vc) < 400. or np.min(vb) < 400. or np.max(vc) > 1150.:
            raise ValueError("Voltage left the EMT model's normal operating domain.")
    return isum, extremum, grid_i2, bus_min, bus_max


@dataclass(frozen=True)
class ReplayCase:
    name: str
    slot: int
    source: VoltageQuality
    tolerance: CellTolerance
    event_time: float
    load_step: tuple = (0., 0., 0.)
    storage_step: tuple = (0., 0., 0.)
    support_step: float = 0.
    freewheel_port: int = -1


def field_energy(cfg, bank, ig, vc, iw, vb):
    line = .5 * cfg.series_inductance * np.dot(ig, ig)
    primary = .5 * np.dot(bank.capacitance, vc**2)
    magnetic = .5 * np.einsum("ci,cij,cj->", iw, bank.inductance, iw)
    secondary = .5 * np.dot(C, vb**2)
    return np.array([line, primary, magnetic, secondary])


def simulate(case, day, seconds, dt, interface=None, settle_s=.15):
    cfg = FeederInterface() if interface is None else interface
    bank = cell_bank(cfg, case.tolerance)
    dt_ctrl = 1. / cfg.controller_hz
    steps = int(round(dt_ctrl / dt))
    windows = int(round(seconds / dt_ctrl))
    if not np.isclose(steps * dt, dt_ctrl, rtol=0., atol=1e-15):
        raise ValueError("Controller and EMT clocks must be commensurate.")
    if not np.isclose(windows * dt_ctrl, seconds):
        raise ValueError("The recording must contain complete controller periods.")
    if abs(case.event_time / dt_ctrl - round(case.event_time / dt_ctrl)) > 1e-7:
        raise ValueError("The command event must coincide with a digital sample.")
    p = day["load"][case.slot] * 1000.
    b = day["battery"][case.slot] * 1000.
    q = float(day["q"][case.slot] * 1000.)
    nominal_p = float(day["pg"][case.slot] * 1000.)
    pcc = float(day["v"][case.slot, int(day["node"]) - 1])
    source = replace(case.source, rms_pu=case.source.rms_pu * pcc)
    src = source.packed()
    warm = int(round(settle_s / dt_ctrl))
    start_time = -warm * dt_ctrl
    grid_angle = source.initial_angle + start_time * 2 * np.pi * (cfg.frequency + source.frequency_offset)
    vg = np.empty(3)
    vb = np.full(3, VDC)
    il = p / vb
    ib = b / vb
    phase_angle = grid_angle - np.arange(3) * 2 * np.pi / 3
    ripple = (nominal_p * np.sin(2 * phase_angle) + q * np.cos(2 * phase_angle)) / (12 * np.pi * cfg.frequency)
    cell_energy = np.repeat(ripple / cfg.cells_per_phase, cfg.cells_per_phase)
    vc = np.sqrt(cfg.nominal_link**2 + 2 * cell_energy / bank.capacitance)
    ig = pq_current(nominal_p, q, cfg.grid_peak * src[0], grid_angle)
    pi_grid = GridController(cfg, bank, source)
    pi_grid.theta = grid_angle % (2 * np.pi)
    pi_port = PortController(p, b, cfg)
    iw = periodic_start(bank, np.r_[0., pi_port.current], vc, vb, cfg.link_hz, start_time)
    energy = np.zeros(9)
    para = np.array([cfg.grid_peak, cfg.frequency, cfg.series_inductance,
                     cfg.series_resistance, cfg.carrier_hz, cfg.link_hz,
                     cfg.dead_time, cfg.junction_temperature])
    out = dict()
    for key, shape in (("igrid", (3,)), ("vgrid", (3,)), ("vcell", (cfg.cells,)),
                       ("vbus", (3,)), ("iload", (3,)), ("ibess", (3,)),
                       ("winding", (cfg.cells, 4)), ("winding_i2", (cfg.cells, 4)),
                       ("winding_peak", (cfg.cells, 4)), ("grid_i2", (3,)),
                       ("field", (4,)), ("exchange", (9,)), ("control", (5,)),
                       ("bus_min", (3,)), ("bus_max", (3,))):
        out[key] = np.zeros((windows + 1,) + shape)
    initial = field_energy(cfg, bank, ig, vc, iw, vb)
    out["time"] = np.arange(windows + 1) * dt_ctrl
    for t in range(-warm, windows + 1):
        instant = t * dt_ctrl
        grid_wave(instant, cfg.grid_peak, cfg.frequency, src, vg)
        if t == 0:
            energy[:] = 0.
            initial = field_energy(cfg, bank, ig, vc, iw, vb)
        if t >= 0:
            for key, val in (("igrid", ig), ("vgrid", vg), ("vcell", vc), ("vbus", vb),
                             ("winding", iw), ("iload", il), ("ibess", ib), ("exchange", energy)):
                out[key][t] = val
            out["field"][t] = field_energy(cfg, bank, ig, vc, iw, vb)
        if t == windows:
            break
        event = instant >= case.event_time - 1e-13
        block_mask = np.arange(3) == (case.freewheel_port if event else -1)
        pl = p + event * np.asarray(case.load_step)
        pb = b + event * np.asarray(case.storage_step)
        pfeed = nominal_p + np.sum(pl - p - pb + b) - (pl - pb)[block_mask].sum()
        mod, control = pi_grid.step(vg, ig, vc, pfeed, q + event * case.support_step,
                                    dt_ctrl)
        ph = pi_port.step(vb, dt_ctrl, block_mask)
        if t >= 0:
            out["control"][t] = control
        result = block(instant, dt, steps, ig, vc, iw, vb, il, ib, mod,
                       ph / (2 * np.pi), bank.bridge_origin, bank.phase_carrier,
                       bank.clock_rate, block_mask, pl, pb, para, src, bank.inverse,
                       bank.copper, bank.switches, bank.capacitance, C, TAUL, TAUS, energy)
        if t >= 0:
            for key, val in zip(("winding_i2", "winding_peak", "grid_i2", "bus_min", "bus_max"), result):
                out[key][t + 1] = val
    out["bus_min"][0] = out["vbus"][0]
    out["bus_max"][0] = out["vbus"][0]
    out["control"][-1] = out["control"][-2]
    net = energy[0] - energy[1] + energy[2] - np.sum(energy[3:])
    stored = out["field"][-1].sum() - initial.sum()
    out["balance_J"] = net - stored
    out["balance_pu"] = abs(net - stored) / max(abs(energy[0]), abs(energy[1]), 1.)
    out["cell_inductance_H"] = bank.inductance
    out["cell_capacitance_F"] = bank.capacitance
    out["settle_s"] = warm * dt_ctrl
    out["pcc_pu"] = pcc
    out["q_schedule_var"] = q
    out["dt_s"] = dt
    out["freewheel_port"] = case.freewheel_port
    return out
