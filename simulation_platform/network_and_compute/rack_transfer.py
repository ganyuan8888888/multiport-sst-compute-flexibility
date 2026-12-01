"""Break-before-make rack transfer, ride-through energy and finite preventive recourse.

Alternate electrical paths are case design connections. A fabric route and a physical
supply connection are different resources. Power restoration alone preserves compute
state only when the local 800-V store stays above its converter undervoltage threshold.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import sqrt

import numpy as np
from scipy.integrate import solve_ivp

from checkpoints import read_plan, seating
from inputs import OUT
from isolation_physics import IsolatedTransformer, WindingState


@dataclass(frozen=True)
class TransferEquipment:
    nominal_voltage: float = 800.
    undervoltage: float = 660.
    restart_threshold: float = 730.
    contact_resistance: float = .044
    series_inductance: float = .16e-3
    discharge_resistance: float = 25000.
    rack_current_limit: float = 118.
    alternate_contact_rating: float = 120.
    hold_s_at_nameplate: float = .015
    rack_limit_kW: tuple = (61.2, 85.8, 61.2)
    detection_s: float = .0015
    isolation_s: float = .0026
    interlock_s: float = .0012
    warm_selection_s: float = .0011
    cold_selection_s: float = .043
    cold_restart_s: float = 41.
    armed_standby_w: float = 34.

    def capacitance(self, port):
        return (2 * self.rack_limit_kW[port] * 1000 * self.hold_s_at_nameplate /
                (self.nominal_voltage**2 - self.undervoltage**2))

    def transfer_delay(self, armed, severity):
        select = self.warm_selection_s if armed else self.cold_selection_s
        return self.detection_s + self.isolation_s * severity + self.interlock_s + select * severity


@dataclass
class RideThrough:
    eligible: bool
    retained: bool
    minimum_v: float
    peak_i: float
    connect_s: float
    restart_s: float
    capacitance: float


def local_trajectory(device, port, kw, armed, severity=1., samples=301):
    c = device.capacitance(port)
    v0 = device.nominal_voltage
    load = max(.1, kw * 1000.)
    dead = device.transfer_delay(armed, severity)
    # Closed-form isolated-capacitor solution with simultaneous resistive leakage and constant power.
    rg = device.discharge_resistance
    def capacitor_square(t):
        return (v0**2 + load * rg) * np.exp(-2 * t / (rg * c)) - load * rg
    t_trip = -.5 * rg * c * np.log((device.undervoltage**2 + load * rg) / (v0**2 + load * rg))
    lost = t_trip < dead
    if lost:
        # On undervoltage the rack PSU trips. Its open input remains connected to leakage only.
        vdead = device.undervoltage * np.exp(-(dead - t_trip) / (rg * c))
    else:
        vdead = sqrt(max(0., capacitor_square(dead)))
    r = device.contact_resistance
    line = device.series_inductance
    dc_limit = device.rack_current_limit
    rate = 1. / .00028
    def branch(t, x, served):
        v, current = x
        target = np.clip((v0 - v) / r, 0., dc_limit)
        # The current regulator cannot exceed the di/dt available from the actual cable voltage.
        requested = (target - current) * rate
        physical_up = max(0., (v0 - r * current - v) / line)
        physical_down = min(0., (-r * current - v) / line)
        di = np.clip(requested, physical_down, physical_up)
        dv = (current - (load / v if served else 0.) - v / rg) / c
        return [dv, di]
    def cutoff(t, x):
        return x[0] - device.undervoltage
    cutoff.terminal = True
    cutoff.direction = -1
    span = .036
    sol = solve_ivp(lambda t, x: branch(t, x, not lost), (0., span),
                    [vdead, 0.], rtol=2e-8, atol=3e-8, max_step=.0001,
                    events=None if lost else cutoff, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    tripped_again = bool(not lost and len(sol.t_events[0]))
    time = np.linspace(0., sol.t[-1], samples)
    v, i = sol.sol(time)
    retained = not lost and not tripped_again
    eligible = load < device.rack_current_limit * device.restart_threshold
    ready = dead if retained else dead + device.cold_restart_s
    return RideThrough(eligible, retained, float(min(v.min(), vdead)), float(max(i)), dead,
                       ready, c), np.c_[dead + time, v, i]


def retention_guard(device, port, kw, armed, severity):
    """Conservative ride-through test for candidate policies before detailed ODE replay.

    The cable-current transient draws additional capacitor energy. Up to two
    current-loop settling times plus the zero-current physical rise time are
    budgeted before the assumed minimum sustainable terminal voltage.
    """
    p = max(kw, .1) * 1000.
    c = device.capacitance(port)
    start = device.nominal_voltage
    trip = device.undervoltage
    reserve = .5 * c * (start**2 - trip**2)
    cable = device.series_inductance * min(p / trip, device.rack_current_limit) / max(start - trip, 1.)
    current_lag = .00056 + cable
    drain = (p + start**2 / device.discharge_resistance) * (device.transfer_delay(armed, severity) + current_lag)
    return drain < reserve and p <= device.rack_current_limit * trip


def alternate(port, rack):
    return (port + (1 if rack % 2 == 0 else 2)) % 3


def rack_loads(method, *, operating_day=None, scheduled_jobs=None):
    data = dict(np.load(OUT / ("day_" + method + ".npz"))) if operating_day is None else operating_day
    inference = np.load(OUT / "day_input.npz")["inference"]
    inference_duty = .86 * np.broadcast_to(data.get('inference_busy', 1.), inference.shape)
    jobs = read_plan(method) if scheduled_jobs is None else scheduled_jobs
    members = seating(jobs, inference)
    weights = np.zeros((288, 3, 4))
    occupied = [[set() for _ in range(3)] for _ in range(288)]
    for job in jobs:
        for k in range(job.duration):
            t = job.start_slot + k
            for srv in members[job.index]:
                weights[t, job.port, srv // 6] += job.duty(k)
                occupied[t][job.port].add(srv)
    for t in range(288):
        for p in range(3):
            idle = sorted(set(range(24)) - occupied[t][p])
            for srv in idle[:inference[t, p]]:
                weights[t, p, srv // 6] += inference_duty[t, p]
    import json
    from inputs import OUT as result_dir
    coeff = json.loads((result_dir / "mapping_coefficients.json").read_text(encoding="utf8"))
    loads = []
    for p, hw in enumerate(("H100", "B200", "H100")):
        floor, high = coeff[hw + "_idle_active_kW"]
        delta = (high - floor) / .955
        baseline = (data["load"][:, p] - weights[:, p].sum(axis=1) * delta) / 4
        loads.append(baseline[:, None] + weights[:, p] * delta)
    rack_kw = np.stack(loads, axis=1)
    if np.max(abs(rack_kw.sum(axis=2) - data["load"])) > 1e-7 or rack_kw.min() <= 0:
        raise ArithmeticError("Rack supply allocation drifted from the calibrated DC load.")
    return rack_kw, weights, members, data


@dataclass
class ScenarioOptions:
    failed_port: int
    severity: float
    routes: list
    lost_cost: np.ndarray
    retained: np.ndarray


def possible_routes(device, failed, installed, current_kw, energy, thermal, severity, bank_kW=100.):
    tr = IsolatedTransformer(failed, WindingState.OPEN)
    all_routes = []
    for mask in range(16):
        destinations = tuple(alternate(failed, r) if (mask >> r) & 1 else -1 for r in range(4))
        branch = current_kw.sum(axis=1).copy()
        branch[failed] = 0.
        routed = np.zeros(3)
        for r, p in enumerate(destinations):
            if p >= 0:
                routed[p] += current_kw[failed, r]
        if any(current_kw[failed, r] * 1000 / device.restart_threshold > device.alternate_contact_rating
               for r in range(4) if destinations[r] >= 0):
            continue
        # Five-minute firm battery support is limited by power and the pre-existing energy.
        emergency_bat = np.clip((energy - 28.) * 3600 / 300. * np.sqrt(.85), 0., bank_kW)
        battery = np.minimum(emergency_bat, np.maximum(0., branch + routed - 410.))
        load = branch + routed - battery
        if max(load) > 450.:
            continue
        point = tr.solve(load * 1000., temperature=thermal)
        if point.phase_margin_rad < 0 or point.current_margin_a < 0:
            continue
        loss_kw = point.losses_w.sum() / 1000.
        if load.sum() + loss_kw > 1250. * .95:
            continue
        all_routes.append((destinations, routed, loss_kw, battery))
    if not all_routes:
        raise RuntimeError("Even local isolation violates the healthy-converter ratings.")
    return all_routes


def policy_set(device, fault_port, kw, energy, thermal, importance, severity, bank_kW=100.):
    routes = possible_routes(device, fault_port, None, kw, energy, thermal, severity, bank_kW)
    penalties = np.full(16, np.inf)
    decisions = np.zeros(16, dtype=int)
    retained = np.zeros((16, 4), dtype=bool)
    for mask in range(16):
        armed = [(mask >> r) & 1 for r in range(4)]
        hold = [retention_guard(device, fault_port, kw[fault_port, r], armed[r], severity) for r in range(4)]
        for k, (route, transfer, loss, battery) in enumerate(routes):
            kept = np.asarray([dest >= 0 and h for dest, h in zip(route, hold)])
            # Cost units are server-equivalent seconds of interruption. An unpowered
            # rack requires network recovery; a tripped dual-fed rack requires reboot.
            stop = np.array([.006 if kept[r] else device.cold_restart_s if route[r] >= 0 else 300.
                             for r in range(4)])
            cost = float(stop @ importance)
            # Electrical ties are resolved by their steady conversion loss, then transferred energy.
            key = cost + 1e-5 * loss + 1e-7 * transfer.sum()
            if key < penalties[mask]:
                penalties[mask] = key
                decisions[mask] = k
                retained[mask] = kept
    return penalties, decisions, retained, routes


def preventive(kw, energy, temp, activity, price, device=None, arm_limit=12):
    device = TransferEquipment() if device is None else device
    options = {}
    severities = (.85, 1.4)
    importance = 1. + activity
    worst = []
    for p in range(3):
        for severity in severities:
            options[p, severity] = policy_set(device, p, kw, energy, temp, importance[p], severity)
        worst.append(np.maximum(options[p, severities[0]][0], options[p, severities[1]][0]))
    # One choice of twelve warm states is shared across every fault and relay timing.
    # Enumerate the exact finite problem; all upper/lower comparisons use identical policies.
    mask = np.arange(16)
    population = np.array([bin(k).count("1") for k in mask])
    # Declared interruption value (USD per server-second) converts warming energy to the same units.
    standby_unit = device.armed_standby_w / 1e6 * (5 / 60) * price / .002
    one, two, three = np.ix_(mask, mask, mask)
    risk = np.maximum(np.maximum(worst[0][one], worst[1][two]), worst[2][three])
    normal = standby_unit * (population[one] + population[two] + population[three])
    total = risk + normal
    count = population[one] + population[two] + population[three]
    total = np.where(count <= arm_limit, total, np.inf)
    index = np.unravel_index(np.argmin(total), total.shape)
    return tuple(int(i) for i in index), options, float(total[index]), float(risk[index])


@lru_cache(maxsize=1)
def recovery_feeder_background():
    from network import background
    return background()


def external_fault_route(device, failed, rack_kw, energy, arm, importance, severity,
                         background_pu, node, reactive_reference, efficiency, bank_kW=100., source_pu=1.04,
                         background_q=None):
    """Select a post-isolation switch state from terminal and network observations."""
    from network import sweep
    from network import case33_cached
    base = rack_kw.sum(axis=1)
    base[failed] = 0.
    available_battery = np.minimum(bank_kW, np.maximum(energy - 28., 0.) * 12. * np.sqrt(.85))
    available_battery[failed] = 0.
    hold = [retention_guard(device, failed, kw, (arm >> r) & 1, severity)
            for r, kw in enumerate(rack_kw[failed])]
    candidates = []
    for switch in range(16):
        route = tuple(alternate(failed, r) if switch & (1 << r) else -1 for r in range(4))
        transfer = np.zeros(3)
        outage = np.full(4, 300.)
        over_contact = False
        for r, target in enumerate(route):
            if target >= 0:
                kw = rack_kw[failed, r]
                over_contact |= kw * 1000. > device.restart_threshold * device.alternate_contact_rating
                transfer[target] += kw
                outage[r] = .006 if hold[r] else device.cold_restart_s
        support = np.minimum(available_battery, np.maximum(0., base + transfer - 410.))
        net = base + transfer - support
        if over_contact or max(net) > 450.:
            continue
        candidates.append((route, support, net.sum() / efficiency, outage @ importance))
    if not candidates:
        raise ArithmeticError("No available post-isolation switch state within the terminal ratings")
    active = np.array([c[2] for c in candidates])
    # A common AC-side rating constrains the delivered reactive input. Q is positive for injection.
    reactive = np.full_like(active, reactive_reference)
    for _ in range(12):
        voltage, current, _ = sweep(background_pu, active, reactive, node, vsub=source_pu, q_mult=background_q)
        apparent = 1250. * voltage[:, node-1]
        limit = np.sqrt(np.maximum(0., apparent**2 - active**2))
        updated = np.clip(reactive_reference, -limit, limit)
        if np.max(abs(updated-reactive)) < 1.e-7:
            break
        reactive = updated
    voltage, current, _ = sweep(background_pu, active, reactive, node, vsub=source_pu, q_mult=background_q)
    violation = np.maximum(0., .95-voltage[:,1:].min(1)) + np.maximum(0., voltage[:,1:].max(1)-1.05)
    violation += np.maximum(0., current.max(1)/300.-1.)
    violation += np.maximum(0., np.hypot(active, reactive)/(1250.*voltage[:,node-1])-1.)
    line_loss = 3.*(current**2 @ case33_cached[1][:,2])/1000.
    best = min(range(len(candidates)), key=lambda k: (violation[k], candidates[k][3], line_loss[k], k))
    return candidates[best][0], candidates[best][1]


def prefault_resources(day,slot):
    # Slot values are the interval endpoints; a trip at its beginning sees the previous endpoint.
    if slot==0:return np.full(3,100.),np.full(4,38.)
    return day["energy"][slot-1],day["Tj"][slot-1]

def decide_fault(method, slot, failed, foundation, severity=1.15, override=None, arm_limit=12, ride_lookup=None):
    rack_kw, activity, members, day = foundation
    equip = TransferEquipment()
    prices = np.load(OUT / "day_input.npz")["price"]
    kw = rack_kw[slot]
    arm = (0, 0, 0)
    worst = None
    if override is not None:
        arm = override
    elif method == "M4":
        arm, _, score, worst = preventive(kw, *prefault_resources(day,slot),
                                         activity[slot], prices[slot], equip, arm_limit)
    elif method == "M1":
        # Aggregate strategy can arm based on its aggregate loading; no task- or port-specific anticipation.
        if kw.sum() > .85 * 1250:
            arm = (15, 15, 15)
    mask = arm[failed]
    if method in ("M1", "M2", "M3static"):
        # The two literature adapters have access to external metering only.
        # The last metered input/output ratio prices conversion losses without exposing the SST state.
        prev = max(0, slot - 1)
        energy = day["energy"][prev].copy() if slot else np.full(3, 100.)
        measured_dc = np.sum(day["load"][prev] - day["battery"][prev])
        efficiency = measured_dc / day["pg"][prev] if measured_dc > 0 and day["pg"][prev] > 0 else .955
        bg = day["feeder_background_p"] if "feeder_background_p" in day else recovery_feeder_background()
        bq = day["feeder_background_q"][slot] if "feeder_background_q" in day else None
        route, battery = external_fault_route(equip, failed, kw, energy, mask, 1. + activity[slot, failed],
                severity, bg[slot], int(day["node"]), day["q"][prev], min(1., efficiency),
                bank_kW=day.get("bank_power_kW",100.),source_pu=day.get("feeder_source_pu",1.04),background_q=bq)
    else:
        scen = policy_set(equip, failed, kw, *prefault_resources(day,slot),
                          1. + activity[slot, failed], severity, bank_kW=day.get("bank_power_kW",100.))
        route, transfer, loss, battery = scen[3][scen[1][mask]]
    result = []
    for r, dest in enumerate(route):
        if dest < 0:
            result.append(None)
        else:
            key = (equip, failed, float(kw[failed, r]), (mask >> r) & 1, severity)
            trace = ride_lookup.get(key) if ride_lookup is not None else None
            if trace is None:
                trace, _ = local_trajectory(*key)
            result.append(trace)
    return arm, route, result, worst, battery
