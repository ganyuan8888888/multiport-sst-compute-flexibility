"""Per-transistor mission loss using actual commutation currents and nonlinear output charge."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator

from electrical import B, CELLS, FS, VDC, exact_cycle, flow_phi, R_WIND
from inputs import OUT


@dataclass
class SwitchLoss:
    conduction: np.ndarray
    diode: np.ndarray
    turn_on: np.ndarray
    turn_off: np.ndarray
    gate_drive: np.ndarray
    transition_a: np.ndarray
    residual_v: np.ndarray
    zvs: np.ndarray
    low_current: np.ndarray
    rms: np.ndarray
    delivered: np.ndarray

    @property
    def semiconductor(self):
        return self.conduction + self.diode + self.turn_on + self.turn_off


class Curves:
    def __init__(self, filename=None):
        path = OUT / "device_curves.npz" if filename is None else filename
        with np.load(path) as src:
            self.data = {k: src[k] for k in src.files}
        d = self.data
        self.resistance_lut = RegularGridInterpolator((d["rds_T_C"], d["rds_I_A"]),
                                                       d["rds_normalized"] * .008)
        self.diode_lut = RegularGridInterpolator((d["diode_T_C"], d["diode_A"]), d["diode_V"])
        self.charge_nodes = {}

    def resistance(self, current, temperature):
        current, temp = np.broadcast_arrays(abs(np.asarray(current)), temperature)
        arg = np.column_stack((np.clip(temp.ravel(), -40., 175.), np.clip(current.ravel(), 0., 300.)))
        return self.resistance_lut(arg).reshape(temp.shape)

    def diode_voltage(self, current, temperature):
        current, temp = np.broadcast_arrays(abs(np.asarray(current)), temperature)
        arg = np.column_stack((np.clip(temp.ravel(), -40., 175.), np.clip(current.ravel(), 1., 300.)))
        return self.diode_lut(arg).reshape(temp.shape)

    def oss_energy(self, v):
        return np.interp(v, self.data["cap_V"], self.data["energy_oss_J"])

    def node_curve(self, volts):
        key = float(volts)
        if key not in self.charge_nodes:
            v = np.linspace(0., key, 1601)
            d = self.data
            c = np.interp(v, d["cap_V"], d["Coss_F"]) + np.interp(key - v, d["cap_V"], d["Coss_F"])
            q = cumulative_trapezoid(c, v, initial=0.)
            self.charge_nodes[key] = v, q
        return self.charge_nodes[key]

    def turn_energy(self, kind, amp, temperature, voltage, rg=1.5):
        amps = np.asarray(amp)
        volts = np.asarray(voltage)
        temp = np.asarray(temperature)
        if np.any(amps > 300.) or np.any(volts > 1000.):
            raise ValueError("Application exceeds the characterized switch domain.")
        d = self.data
        energies = []
        for dc in (600, 800):
            arr = d["E" + kind + "_" + str(dc) + "_J"]
            values = np.interp(np.maximum(amps, 25.), d["current_A"], arr)
            # Published double-pulse sweeps begin at 25 A. Below it interpolate to
            # the calculated hard-turn-on capacitance energy or zero turn-off energy.
            at_zero = self.oss_energy(dc) if kind == "on" else 0.
            values = np.where(amps >= 25., values, at_zero + (values - at_zero) * amps / 25.)
            energies.append(values)
        e600, e800 = energies
        above = e600 + (e800 - e600) * (volts - 600.) / 200.
        low = np.maximum(0., e600 - (self.oss_energy(600.) if kind == "on" else 0.)) * volts / 600.
        if kind == "on":
            low += self.oss_energy(volts)
        voltage_adjusted = np.where(volts >= 600., above, low)
        temperature_factor = np.interp(temp, d["energy_T_C"], d["temp_" + kind])
        gate_factor = np.interp(rg, d["gate_R_ohm"], d["rg_" + kind])
        return np.maximum(0., voltage_adjusted) * temperature_factor * gate_factor


def deadtime_charge(curves, amp, target_high, voltage, blank):
    """Move the two output capacitances using measured Q(V), conserving leg charge."""
    voltages, charge = curves.node_curve(voltage)
    direction = 1. if target_high else -1.
    natural = -amp * direction
    if natural <= 0.:
        return voltage, blank, False
    delivered = natural * blank
    if delivered >= charge[-1]:
        return 0., max(0., blank - charge[-1] / natural), True
    traveled = np.interp(delivered, charge, voltages)
    return voltage - traveled, 0., False


def active_devices(g):
    if g > 0.:
        return (0, 3)
    return (1, 2)


def switching_cycle(curves, phase, temperature, volts=None, inverse=B,
                    switching_hz=FS, blank=120e-9, mode="charge"):
    if mode not in ("charge", "hard"):
        raise ValueError("Unknown switching boundary.")
    if volts is None:
        volts = np.full(4, VDC)
    temp = np.broadcast_to(temperature, (4, 4))
    p, rms, knots, i, gate = exact_cycle(phase / (2 * np.pi), volts, inverse,
                                         switching_hz, return_trace=True)
    conduction = np.zeros((4, 4))
    diode = np.zeros_like(conduction)
    on = np.zeros_like(conduction)
    off = np.zeros_like(conduction)
    gate_w = np.full_like(conduction, 472e-9 * 19. * switching_hz)
    comm = np.zeros((4, 2))
    residual = np.zeros((4, 2))
    zvs = np.zeros((4, 2), dtype=bool)
    sub25 = np.zeros((4, 2), dtype=bool)
    # Three-point Gauss integration of the nonlinear conduction curve on each
    # exact magnetic interval. Temperature is local to each of the sixteen switches.
    for abscissa, weight in ((.5 * (1 - np.sqrt(.6)), 5 / 18), (.5, 4 / 9),
                             (.5 * (1 + np.sqrt(.6)), 5 / 18)):
        amp = (1 - abscissa) * i[:-1] + abscissa * i[1:]
        fraction = weight * np.diff(knots)
        for chip, sign in enumerate((1., -1., -1., 1.)):
            on_state = gate * sign > 0
            rr = curves.resistance(amp, temp[:, chip])
            conduction[:, chip] += (fraction[:, None] * on_state * amp**2 * rr).sum(axis=0)
    for port in range(4):
        for edge, offset in enumerate((0., .5)):
            t = (phase[port] / (2 * np.pi) + offset) % 1.
            amp = float(np.interp(t, knots, i[:, port]))
            comm[port, edge] = amp
            sub25[port, edge] = abs(amp) < 25.
            for leg in (0, 1):
                target_high = (edge == 0) != (leg == 1)
                current = amp if leg == 0 else -amp
                incoming = leg * 2 + (0 if target_high else 1)
                outgoing = leg * 2 + (1 if target_high else 0)
                vblock, tdiode, soft = deadtime_charge(curves, current, target_high,
                                                       volts[port], blank)
                if mode == "hard":
                    soft, vblock = False, volts[port]
                # Symmetric legs have the same residual Vds on a bipolar transition.
                residual[port, edge] = vblock
                zvs[port, edge] = soft
                eon = curves.turn_energy("on", abs(current), temp[port, incoming], vblock)
                eoff = curves.turn_energy("off", abs(current), temp[port, outgoing], volts[port])
                on[port, incoming] += switching_hz * eon
                off[port, outgoing] += switching_hz * eoff
                if tdiode:
                    # The natural diode path belongs to the incoming switch after
                    # a completed soft transition and to the outgoing device otherwise.
                    body = incoming if soft else outgoing
                    drop = curves.diode_voltage(current, temp[port, body])
                    diode[port, body] += switching_hz * tdiode * abs(current) * drop
                MOS = curves.resistance(current, temp[port, incoming])
                correction = switching_hz * blank * current**2 * MOS
                conduction[port, incoming] -= min(conduction[port, incoming], correction)
    return SwitchLoss(conduction, diode, on, off, gate_w, comm, residual, zvs,
                      sub25, rms, p)


@dataclass
class ThermalStep:
    temperature: np.ndarray
    losses: SwitchLoss
    residual_k: float
    iterations: int
    plate: float


class CellThermal:
    def __init__(self, curves, ambient=38., cooler_k_w=.045, cooler_tau_s=180.):
        self.curves = curves
        self.r = curves.data["foster_K_W"]
        self.tau = curves.data["foster_s"]
        self.ambient = float(ambient)
        self.plate_r = cooler_k_w
        self.plate_tau = cooler_tau_s
        self.poles = np.zeros((4, 4, len(self.r)))
        self.plate = 0.
        self.tj = np.full((4, 4), self.ambient)

    def advance(self, phase, dt, mode="charge"):
        e = np.exp(-dt / self.tau)
        ep = np.exp(-dt / self.plate_tau)
        t = self.tj.copy()
        for k in range(28):
            sample = switching_cycle(self.curves, phase, t, mode=mode)
            watts = sample.semiconductor
            heat = e * self.poles + (1 - e) * watts[:, :, None] * self.r
            plate = ep * self.plate + (1 - ep) * self.plate_r * watts.sum()
            fresh = self.ambient + heat.sum(axis=2) + plate
            err = np.max(abs(fresh - t))
            if err < 5e-7:
                break
            t = fresh
        else:
            raise RuntimeError("The device-level electrothermal fixed point did not converge.")
        self.tj = fresh
        self.poles = heat
        self.plate = plate
        return ThermalStep(fresh.copy(), sample, float(err), k + 1, float(plate))


def one_day(method):
    from thermal import rainflow, relative_range
    day = np.load(OUT / f"day_{method}.npz")
    curves = Curves()
    model = CellThermal(curves)
    record = {"Tj": [], "Pchip": [], "pon": [], "poff": [], "pdiode": [], "pcond": [],
              "zvs": [], "edge_A": [], "residual_V": [], "below25": [], "plate": [],
              "solver_residual_K": [], "solver_iterations": []}
    for phase in day["phase"]:
        step = model.advance(phase, 300.)
        loss = step.losses
        for name, val in (("Tj", step.temperature), ("Pchip", loss.semiconductor),
                          ("pon", loss.turn_on), ("poff", loss.turn_off),
                          ("pdiode", loss.diode), ("pcond", loss.conduction),
                          ("zvs", loss.zvs), ("edge_A", loss.transition_a),
                          ("residual_V", loss.residual_v), ("below25", loss.low_current),
                          ("plate", step.plate), ("solver_residual_K", step.residual_k),
                          ("solver_iterations", step.iterations)):
            record[name].append(val)
    record = {k: np.asarray(v) for k, v in record.items()}
    damage = np.zeros((4, 4))
    for p in range(4):
        for dev in range(4):
            counts = rainflow(np.r_[38., record["Tj"][:, p, dev]])
            damage[p, dev] = sum(relative_range(counts[:, 0], counts[:, 1]) * counts[:, 2])
    record["damage_index"] = damage
    np.savez_compressed(OUT / f"device_mission_{method}.npz", **record)
    return method, float(record["Tj"].max()), float(record["below25"].mean())


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(one_day, ("M1", "M2", "M3", "M4"))))
