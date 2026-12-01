"""Independent finite-game certification, connected boundary facets and directional margins."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from recovery import H, EMAX, HOTMAX, kernel
from inputs import OUT


@dataclass(frozen=True)
class GamePoint:
    cap: int
    energy: int
    heat: int
    pipeline: int
    debt: int
    horizon: int


class ForwardOracle:
    def __init__(self, capacity):
        self.capacity = capacity

    @lru_cache(None)
    def feasible(self, energy, heat, in_flight, debt, left):
        if left == 0:
            return debt == 0
        for migration in (0, 1):
            for burst in (0, 1, 2):
                if migration + burst > energy:
                    continue
                next_heat = max(0, heat - int(burst == 0) + burst)
                if next_heat > HOTMAX:
                    continue
                all_branches = True
                for new_arrival in (2, 3):
                    severe = new_arrival - 2
                    service = max(0, self.capacity - heat // 2) + 2 * burst + 2 * in_flight
                    completed = max(0, service - severe)
                    remaining = max(0, debt + new_arrival - completed)
                    ok = self.feasible(energy - burst - migration, min(next_heat + severe, HOTMAX),
                                       migration, remaining, left - 1)
                    if not ok:
                        all_branches = False
                        break
                if all_branches:
                    return True
        return False

    def boundary(self, energy, heat, in_flight, horizon):
        upper = horizon * (self.capacity + 6)
        if not self.feasible(energy, heat, in_flight, 0, horizon):
            return -1
        lo, hi = 0, upper + 1
        while hi - lo > 1:
            q = (lo + hi) // 2
            if self.feasible(energy, heat, in_flight, q, horizon):
                lo = q
            else:
                hi = q
        return lo


@dataclass
class Frontier:
    capacity: np.ndarray
    energy: np.ndarray
    debt: np.ndarray
    heat: int
    horizon: int
    pipeline: int

    @classmethod
    def solve(cls, horizon, heat, pipeline=0):
        cap = np.arange(0, 11)
        e = np.arange(0, EMAX + 1)
        debt = np.array([np.maximum(kernel(c, horizon)[0, :, heat, pipeline], -1) for c in cap])
        if np.min(np.diff(debt, axis=0)) < 0 or np.min(np.diff(debt, axis=1)) < 0:
            raise ArithmeticError("The finite safe frontier should be monotone in available resources.")
        return cls(cap, e, debt, heat, horizon, pipeline)

    def classify(self, point):
        if point.heat != self.heat or point.horizon != self.horizon or point.pipeline != self.pipeline:
            raise ValueError("Point belongs to a different operating slice.")
        if not 0 <= point.cap <= self.capacity[-1] or not 0 <= point.energy <= self.energy[-1]:
            return False
        return point.debt <= self.debt[point.cap, point.energy] and point.debt >= 0

    def guard(self, capacity_real, usable_kwh, debt_real):
        # Conservative translation from continuous coordinates to the finite ledger.
        c, e = int(np.floor(capacity_real)), int(np.floor(usable_kwh / 1.5))
        d = int(np.ceil(debt_real))
        point = GamePoint(c, e, self.heat, self.pipeline, d, self.horizon)
        return self.classify(point)

    def visible_faces(self):
        # Height is the highest admitted debt. Coplanar neighbors share all vertices;
        # exposed faces describe staircase cells after the stated floor/ceil mapping.
        faces = []
        h = self.debt
        for i, j in np.ndindex(h.shape):
            top = h[i, j]
            if top <= 0:
                continue
            e = 1.5 * self.energy[j]
            boundary = np.array([[i, e], [i + 1, e], [i + 1, e + 1.5], [i, e + 1.5]])
            faces.append(np.c_[boundary, np.full(4, top)])
            neighbors = ((i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j))
            for edge, (ni, nj) in enumerate(neighbors):
                other = max(0, h[ni, nj]) if 0 <= ni < h.shape[0] and 0 <= nj < h.shape[1] else 0
                if other >= top:
                    continue
                u, v = boundary[edge], boundary[(edge + 1) % 4]
                faces.append(np.array([[*u, other], [*v, other], [*v, top], [*u, top]]))
        return np.array(faces)

    def axis_margins(self, p):
        if not self.classify(p):
            return None
        cap0 = int(self.capacity[self.debt[:, p.energy] >= p.debt].min())
        e0 = int(self.energy[self.debt[p.cap] >= p.debt].min())
        return p.cap - cap0, 1.5 * (p.energy - e0), int(self.debt[p.cap, p.energy] - p.debt)


def study():
    rows, geometry, reference = [], {}, []
    oracles = {c: ForwardOracle(c) for c in range(11)}
    for horizon, heat, pipeline in product((1, 2, 3, 6), range(HOTMAX + 1), (0, 1)):
        f = Frontier.solve(horizon, heat, pipeline)
        for c, e in np.ndindex(f.debt.shape):
            value = int(f.debt[c, e])
            # All 5720 grid frontiers are cross-checked, including the no-action states.
            bound = oracles[c].boundary(e, heat, pipeline, horizon)
            if value != bound:
                raise ArithmeticError(f"Inverse and independent forward boundary disagree at {c,e,heat,pipeline,horizon}")
            dp0 = max(-1, value - 1)
            rows.append((horizon, heat, pipeline, c, e, e * 1.5, value, bound, dp0))
        if horizon in (3, 6) and heat in (0, 4) and pipeline == 0:
            geometry[f"H{horizon}_T{heat}"] = f.visible_faces()
    columns = ["horizon", "heat", "pipeline", "capacity", "energy_units", "usable_kWh",
               "inverse_max_debt", "forward_max_debt", "below_boundary"]
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(OUT / "backward_forward_frontier.csv", index=False)
    np.savez_compressed(OUT / "recovery_frontier_facets.npz", **geometry)
    for label in ("M1", "M2", "M3", "M4"):
        x = pd.read_csv(OUT / ("fault_" + label + ".csv"))
        for t, group in x.groupby(["slot", "port"]):
            row = group.iloc[0]
            f = Frontier.solve(H, int(row.heat_class))
            p = GamePoint(int(row.capacity), int(row.energy_units), int(row.heat_class), 0, int(row.debt), H)
            margins = f.axis_margins(p)
            reference.append(dict(method=label, slot=t[0], failed_port=t[1]+1, certified=f.classify(p),
                                  actual_paths=(group.end_debt == 0).sum(),
                                  spare_capacity=(margins[0] if margins else np.nan),
                                  spare_kWh=(margins[1] if margins else np.nan),
                                  spare_debt=(margins[2] if margins else np.nan)))
    pd.DataFrame(reference).to_csv(OUT / "recovery_directional_margins.csv", index=False)
    print(len(table), "matched inverse/forward boundaries")


if __name__ == "__main__":
    study()
