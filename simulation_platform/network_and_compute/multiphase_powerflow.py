"""Rectangular Newton and nodal sensitivities on the passive SMART-DS admittance.

All element primitives, transformer connections and grounding come from the published
DSS circuit. Only the passive network is exported. Load constitutive relations, KCL,
line-search, sensitivities and acceptance residuals are solved here separately.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import numpy as np
from scipy.sparse import bmat, csc_matrix, csr_matrix, diags, vstack
from scipy.sparse.linalg import splu
from inputs import DATA


def complex_from_pairs(a):
    y = np.ascontiguousarray(a)
    if np.iscomplexobj(y):
        return y.astype(np.complex128, copy=False)
    if y.size % 2:
        raise ValueError("Odd-length interleaved electrical array.")
    return y.astype(np.float64, copy=False).view(np.complex128)


def rectangular(y):
    return bmat([[y.real, -y.imag], [y.imag, y.real]], format="csc")


def combine(i):
    n = len(i) // 2
    return i[:n] + 1j * i[n:]


def split(z):
    return np.r_[z.real, z.imag]


@dataclass
class LoadConnection:
    name: str
    phases: tuple
    node: str
    connection: str
    voltage: float
    power: complex
    vmin: float
    vmax: float


@dataclass
class Boundary:
    names: list
    node_volts: np.ndarray
    open_volts: np.ndarray
    admittance: csc_matrix
    entries: list
    facility_bus: str


def extract_passive(target_bus):
    import opendssdirect as api
    dss = api.NewContext()
    directory = os.getcwd()
    try:
        dss.Text.Command("compile [" + str(DATA / "smart" / "Master.dss") + "]")
        dss.Solution.Solve()
        entries = []
        for name in dss.Loads.AllNames():
            dss.Loads.Name(name)
            if dss.Loads.Model() != 1:
                raise ValueError("Unsupported published load model.")
            wire = dss.CktElement.BusNames()[0].lower().split(".")
            nph = dss.CktElement.NumPhases()
            order = dss.CktElement.NodeOrder()
            conn = "delta" if dss.Loads.IsDelta() else "wye"
            phase = tuple(order[:nph + (nph < 3 and conn == "delta")])
            if conn == "wye" and any(order[nph:]):
                raise ValueError("A non-ground wye neutral requires an explicit terminal incidence.")
            voltage = dss.Loads.kV() * 1e3 / (np.sqrt(3.) if nph > 1 and conn == "wye" else 1.)
            power = (dss.Loads.kW() + 1j * dss.Loads.kvar()) * 1e3
            entries.append(LoadConnection(name, phase, wire[0], conn, voltage, power,
                                          dss.Loads.Vminpu(), dss.Loads.Vmaxpu()))
        dss.Text.Command("batchedit Load..* enabled=no")
        dss.Solution.Solve()
        names = [node.lower() for node in dss.Circuit.YNodeOrder()]
        vals = complex_from_pairs(dss.Circuit.YNodeVArray())
        spdata, idx, ptr = dss.YMatrix.getYsparse()
        mat = csc_matrix((spdata, idx, ptr), shape=(len(vals), len(vals)))
        nominal = []
        for node in names:
            bus = node.rsplit(".", 1)[0]
            dss.Circuit.SetActiveBus(bus)
            nominal.append(dss.Bus.kVBase() * 1e3)
        if min(nominal) <= 0. or max(abs(vals)) <= 4000.:
            raise RuntimeError("SMART-DS passive open-circuit import failed.")
        return Boundary(names, np.array(nominal), vals, mat, entries, target_bus.lower())
    finally:
        os.chdir(directory)


@dataclass
class CircuitSolution:
    v: np.ndarray
    kcl_max_A: float
    iterations: int
    guard_activations: int


class MultiphaseAC:
    def __init__(self, boundary):
        self.net = boundary
        ix = {v: i for i, v in enumerate(boundary.names)}
        loads = list(boundary.entries)
        self.port = np.array([ix[f"{boundary.facility_bus}.{i}"] for i in (1, 2, 3)])
        # As in OpenDSS the facility allocation is equipower across the three phases.
        loads.append(LoadConnection("sst", (1, 2, 3), boundary.facility_bus, "wye",
                                    boundary.node_volts[self.port[0]], 0j, .95, 1.05))
        row, col, value = [], [], []
        power, voltage, vmin, vmax, names = [], [], [], [], []
        for item in loads:
            if item.connection == "wye":
                branches = [(p, 0) for p in item.phases]
            elif len(item.phases) == 3:
                branches = list(zip(item.phases, np.roll(item.phases, -1)))
            elif len(item.phases) == 2:
                branches = [tuple(item.phases)]
            else:
                raise ValueError("Delta branch lacks a return conductor.")
            for p, q in branches:
                k = len(power)
                for phase, sign in ((p, 1.), (q, -1.)):
                    if phase:
                        row.append(k)
                        col.append(ix[f"{item.node}.{phase}"])
                        value.append(sign)
                power.append(item.power / len(branches))
                voltage.append(item.voltage)
                vmin.append(item.vmin)
                vmax.append(item.vmax)
                names.append(item.name)
        self.c = csr_matrix((value, (row, col)), shape=(len(power), len(ix)))
        self.s = np.array(power)
        self.vnom = np.array(voltage)
        self.low, self.high = np.asarray(vmin), np.asarray(vmax)
        self.names = np.asarray(names)
        self.facility = self.names == "sst"
        self.n = len(ix)
        self.live = abs(boundary.open_volts) / boundary.node_volts > .1
        self.yr = rectangular(boundary.admittance)
        self.ref_scale = np.tile(boundary.node_volts, 2)
        self.voltage_scaling = diags(self.ref_scale, format="csc")

    def branch_power(self, multiplier, p_kw, q_kvar):
        z = self.s * multiplier
        z[self.facility] = (p_kw - 1j * q_kvar) * 1e3 / self.facility.sum()
        return z

    def currents(self, v, s):
        u = self.c @ v
        r = abs(u) / self.vnom
        # Published Model-1 settings switch to constant impedance outside the
        # declared interval. Thresholds of the added facility follow its DSS load.
        damped = np.clip(r, self.low, self.high)
        radial = 1. / (self.vnom * damped)**2
        current = s.conj() * radial * u
        return u, r, radial, current

    def residual(self, v, s, open_v):
        _, _, _, curr = self.currents(v, s)
        return self.net.admittance @ (v - open_v) + self.c.T @ curr

    def jacobian(self, v, s):
        u, r, radial, _ = self.currents(v, s)
        active = (r > self.low) & (r < self.high)
        dr = -2. * radial**2 * active
        dx = s.conj() * (radial + u * dr * u.real)
        dy = s.conj() * (1j * radial + u * dr * u.imag)
        def lift(a):
            return self.c.T @ diags(a) @ self.c
        return self.yr + bmat([[lift(dx.real), lift(dy.real)],
                               [lift(dx.imag), lift(dy.imag)]], format="csc")

    def solve(self, p, q, multiplier, previous=None, source_scale=1.0):
        s = self.branch_power(multiplier, p, q)
        open_v = source_scale * self.net.open_volts
        v = open_v.copy() if previous is None else previous.copy()
        for k in range(16):
            residual = self.residual(v, s, open_v)
            peak = float(np.max(abs(residual)))
            if peak < 8e-7:
                break
            jac = self.jacobian(v, s) @ self.voltage_scaling
            step = combine(splu(jac.tocsc()).solve(-split(residual)) * self.ref_scale)
            weight = 1.
            for _ in range(16):
                candidate = v + weight * step
                if np.max(abs(self.residual(candidate, s, open_v))) < peak:
                    v = candidate
                    break
                weight *= .5
            else:
                raise ArithmeticError(f"Phasor line search failed, maximum KCL {peak:g} A")
        else:
            raise ArithmeticError("Rectangular Newton exceeded its iteration budget.")
        _, r, _, _ = self.currents(v, s)
        return CircuitSolution(v, peak, k, int(np.sum((r < self.low) | (r > self.high))))

    def sensitivities(self, solution, p, q, multiplier):
        v = solution.v
        s = self.branch_power(multiplier, p, q)
        u, r, radial, _ = self.currents(v, s)
        factor = u * radial
        dsd = np.zeros((len(s), 3), complex)
        dsd[self.facility, 0] = 1000. / 3.
        dsd[self.facility, 1] = -1j * 1000. / 3.
        dsd[:, 2] = self.s
        rhs = -(self.c.T @ (factor[:, None] * dsd.conj()))
        jac = self.jacobian(v, s) @ self.voltage_scaling
        z = splu(jac.tocsc()).solve(np.vstack((rhs.real, rhs.imag))) * self.ref_scale[:, None]
        dv = z[:self.n] + 1j * z[self.n:]
        magnitude = (dv * (v.conj() / abs(v))[:, None]).real / self.net.node_volts[:, None]
        angle = (dv / v[:, None]).imag
        return dv, magnitude, angle

    def sequences(self, v):
        rotate = np.exp(2j * np.pi / 3.)
        seq = np.array([[1., 1., 1.], [1., rotate, rotate**2], [1., rotate**2, rotate]]) / 3.
        zero, positive, negative = seq @ v[self.port]
        return zero, positive, negative

    def local_statistics(self, state):
        pu = abs(state.v) / self.net.node_volts
        zero, pos, neg = self.sequences(state.v)
        return np.r_[pu[self.live].min(), pu[self.live].max(), pu[self.port], 100. * abs(neg / pos),
                     state.kcl_max_A, state.guard_activations]


def audit_against_dss():
    import pandas as pd
    from inputs import OUT
    from network import background
    snapshot = np.load(OUT / "smart_day.npz")
    model = MultiphaseAC(extract_passive(str(snapshot["bus"])))
    bkg = background()
    rows = []
    for m in ("M1", "M2", "M3", "M4"):
        d = np.load(OUT / ("day_" + m + ".npz"))
        reference = snapshot[m]
        traces = []
        prev = None
        for t, (pg, q, mult) in enumerate(zip(d["pg"], d["q"], bkg)):
            result = model.solve(pg, q, mult, prev)
            prev = result.v
            stats = model.local_statistics(result)
            if m=="M4":
                traces.append(abs(result.v[model.live])/model.net.node_volts[model.live])
            difference = stats[:5] - reference[t, :5]
            rows.append((m, t, *stats, np.max(abs(difference)), result.iterations))
        if traces:
            np.savez_compressed(OUT/"full_phase_voltage_M4.npz", voltage_pu=np.asarray(traces),
                                conductor=np.asarray(model.net.names)[model.live])
    columns = ["method", "slot", "Vmin_pu", "Vmax_pu", "A_pu", "B_pu", "C_pu",
               "negative_pct", "kcl_A", "loads_in_impedance_mode", "independent_max_pu", "iterations"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(OUT / "multiphase_ac_check.csv", index=False)
    # The empirical cross-solver discrepancy is retained even if it exceeds target.
    if df.independent_max_pu.max() > 1.e-4:
        raise RuntimeError(f"OpenDSS and rectangular Newton differ by {df.independent_max_pu.max():g} pu")
    return df


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        print(audit_against_dss().groupby("method")[["kcl_A", "independent_max_pu"]].max())
