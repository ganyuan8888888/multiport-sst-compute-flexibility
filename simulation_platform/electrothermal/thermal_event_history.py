"""Time-resolved cycle attribution for the chip and bridge histories used by the mission."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from inputs import OUT
from thermal import rainflow, relative_range


@dataclass(frozen=True)
class TemperaturePoint:
    index: int
    value: float


@dataclass(frozen=True)
class TimedCycle:
    start: TemperaturePoint
    end: TemperaturePoint
    known_at: int
    multiplicity: float
    residue: bool

    @property
    def range(self):
        return abs(self.end.value - self.start.value)

    @property
    def center(self):
        return .5 * (self.end.value + self.start.value)

    @property
    def loss(self):
        return self.multiplicity * relative_range(self.range, self.center)


def reversals(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Temperature series must be a finite one-dimensional signal")
    active = np.r_[0, np.flatnonzero(np.diff(values) != 0.) + 1]
    if len(active) < 2:
        return [TemperaturePoint(0, float(values[0]))]
    moves = np.diff(values[active])
    corners = np.r_[True, moves[1:] * moves[:-1] < 0, True]
    return [TemperaturePoint(int(i), float(values[i])) for i in active[corners]]


def timed_cycles(values):
    stack = []
    ledger = []
    for event in reversals(values):
        stack.append(event)
        while len(stack) >= 3:
            a, b, c = stack[-3:]
            if abs(c.value - b.value) < abs(b.value - a.value):
                break
            half = len(stack) == 3
            ledger.append(TimedCycle(a, b, c.index, .5 if half else 1., False))
            if half:
                stack.pop(0)
            else:
                stack[-3:] = [c]
    # Residue becomes known on closure of the observation window. The associated
    # physical excursion occurred between its original pair of reversals.
    for a, b in zip(stack, stack[1:]):
        ledger.append(TimedCycle(a, b, len(values) - 1, .5, True))
    return ledger


def independent_check(temperature, cycles, expected):
    independently = rainflow(temperature)
    tuples = sorted((c.range, c.center, c.multiplicity) for c in cycles)
    reference = sorted(tuple(row) for row in independently)
    if not np.allclose(tuples, reference, rtol=0., atol=1.e-12):
        raise ArithmeticError("Different reversals were counted in the two rainflow solvers")
    damage = sum(c.loss for c in cycles)
    if abs(damage - expected) > 3.e-11 * max(damage, 1.e-12):
        raise ArithmeticError("Timed cycle damage differs from the semiconductor ledger")
    return damage


def attributed_slots(temperature, cycles):
    """Allocate each known fatigue contribution to its original physical excursion.

    Excursion weights are proportional to absolute temperature travel between
    its turning points. Both overlap of independent fatigue loops and the
    start-up excursion may be present. This is a retrospective attribution.
    """
    dtemp = abs(np.diff(temperature))
    share = np.zeros(len(dtemp))
    counts = np.zeros(len(dtemp))
    amplitudes = np.zeros(len(dtemp))
    known = np.zeros(len(dtemp))
    for cycle in cycles:
        left = cycle.start.index
        right = cycle.end.index
        arc = dtemp[left:right]
        if not len(arc) or arc.sum() < cycle.range - 1.e-9:
            raise ArithmeticError("A fatigue excursion has no matching temperature travel")
        share[left:right] += cycle.loss * arc / arc.sum()
        k = max(0, right - 1)
        counts[k] += cycle.multiplicity
        amplitudes[k] = max(amplitudes[k], cycle.range)
        known[max(0, cycle.known_at - 1)] += cycle.loss
    if not np.isclose(share.sum(), known.sum(), rtol=4.e-13, atol=1.e-17):
        raise ArithmeticError("Allocated and recognized total damage differ")
    return share, counts, amplitudes, known


def mission(methods=("M1","M2","M3","M4"),prefix=""):
    rows = []
    cycles_out = []
    for method in methods:
        with np.load(OUT / ("device_mission_" + method + ".npz")) as d:
            for bridge in range(4):
                for chip in range(4):
                    temperature = np.r_[38., d["Tj"][:, bridge, chip]]
                    cycles = timed_cycles(temperature)
                    independent_check(temperature, cycles, d["damage_index"][bridge, chip])
                    share, counts, amplitudes, known = attributed_slots(temperature, cycles)
                    for t, (loss, count, amp) in enumerate(zip(share, counts, amplitudes)):
                        rows.append((method, bridge, chip, t, temperature[t+1], loss, count, amp, known[t]))
                    for cycle in cycles:
                        cycles_out.append((method, bridge, chip, cycle.start.index, cycle.end.index,
                                           cycle.known_at, cycle.range, cycle.center, cycle.multiplicity,
                                           cycle.residue, cycle.loss))
    df = pd.DataFrame(rows, columns=["method","bridge","chip","slot","Tj_C","attributed_damage",
                                    "counts","largest_cycle_K","recognized_damage"])
    cf = pd.DataFrame(cycles_out, columns=["method","bridge","chip","start","end","recognition","delta_K",
                                          "mean_C","weight","residual","relative_damage"])
    df.to_csv(OUT / (prefix+"cycle_attributed_thermal_mission.csv"), index=False)
    cf.to_csv(OUT / (prefix+"turning_point_chronology.csv"), index=False)


if __name__ == "__main__":
    mission()
