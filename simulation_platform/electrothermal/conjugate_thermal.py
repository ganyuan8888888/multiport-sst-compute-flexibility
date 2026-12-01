"""Nonlinear backward-Euler conduction and finite-volume upwind coolant enthalpy."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from package_mesh import PackageMesh
from coolant_flow import Channel, Liquid, ParallelManifold


@dataclass
class ThermalState:
    solid: np.ndarray
    water: np.ndarray
    elapsed: float = 0.


@dataclass
class EnergyStep:
    source_J: float
    solid_J: float
    liquid_J: float
    outlet_J: float
    closure_J: float
    pump_power_W: float
    flow_kg_s: np.ndarray
    residual_K: float
    iterations: int


class ColdPlateModule:
    def __init__(self, refine=1, tim_mm=.07, flow_l_min=1.2):
        self.mesh = PackageMesh(refine, tim_mm)
        self.liquid = Liquid()
        self.channels = [Channel(w, .0017, self.mesh.xf[-1], kin, 1.)
                         for w, kin in zip([.0033, .0036, .0036, .0033], [1.22, .9, 1., 1.30])]
        self.manifold = ParallelManifold(self.channels, self.liquid)
        self.flow_l_min = flow_l_min
        m = self.mesh
        self.channel_id = np.minimum((m.y[m.j[m.bottom]] * 1000. / 5.).astype(int), len(self.channels) - 1)
        self.nx = len(m.x)
        water_vol = np.array([c.area * m.dx for c in self.channels])
        self.fluid_mass = water_vol * self.liquid.fields(38.)[0]
        self.flow_index = m.n + np.arange(water_vol.size).reshape(water_vol.shape)
        self.dimension = m.n + water_vol.size
        self.bottom_to_fluid = self.flow_index[self.channel_id, m.i[m.bottom]]
        self.die_share = np.array([[.5, .5, 0., 0.], [0., 0., .5, .5]])

    def initial(self, inlet=38.):
        return ThermalState(np.full(self.mesh.n, inlet), np.full(self.flow_index.shape, inlet), 0.)

    def boundary(self, water, inlet):
        mixture = np.average(water, axis=1, weights=self.mesh.dx)
        total = self.flow_l_min * self.liquid.fields(inlet)[0] / 60000.
        hydraulic = self.manifold.distribute(total, mixture)
        h = np.array([duct.heat_transfer(w, temp, self.mesh.x, self.liquid)[0]
                      for duct, w, temp in zip(self.channels, hydraulic.mass_kg_s, water)])
        m = self.mesh
        # Effective base projection equals the heated-channel wall footprint; ribs
        # have zero convection here. In-plane wall spreading is resolved by FVM.
        fractions = np.array([c.width / .005 for c in self.channels])
        a = m.face[m.bottom] * fractions[self.channel_id]
        hi = h[self.channel_id, m.i[m.bottom]]
        g = a / (1. / hi + .5 * m.dz[0] / m.k25[m.bottom])
        return hydraulic, g

    def source(self, switches, prior, balancing=True):
        p = np.asarray(switches)
        if p.shape != (2,) or np.min(p) < 0.:
            raise ValueError("Two nonnegative switch losses must be specified.")
        if balancing:
            # Positive Rds(on) tempco causes a hot parallel chip to relinquish
            # current; equal nominal contributions determine the zero-offset split.
            t = self.mesh.junction_average(prior)
            share = self.die_share / np.maximum(.45, 1. + .0051 * (t - 25.))[None, :]
            share /= share.sum(axis=1, keepdims=True)
        else:
            share = self.die_share
        return self.mesh.die_weights @ (p @ share)

    def linearize(self, old, solid, water, inlet, loads, dt, balancing):
        mesh = self.mesh
        hydraulic, gb = self.boundary(water, inlet)
        source = self.source(loads, solid, balancing)
        gs = mesh.transport(solid)
        c_s = mesh.specific_storage(old.solid, solid)
        c_w = self.fluid_mass * self.liquid.secant_cp(water, old.water)
        diag = np.r_[c_s, c_w.ravel()] / dt
        rhs = diag * np.r_[old.solid, old.water.ravel()]
        rhs[:mesh.n] += source
        # Symmetric face contribution, including the fluid-solid interface.
        left = np.r_[mesh.start, mesh.bottom]
        right = np.r_[mesh.end, self.bottom_to_fluid]
        g = np.r_[gs, gb]
        diag += np.bincount(left, weights=g, minlength=self.dimension)
        diag += np.bincount(right, weights=g, minlength=self.dimension)
        # The secant h(Ti)-h(Ti-1) integrates exactly at the converged interface
        # temperatures. There is no artificial source at a solid material transition.
        upstream = np.c_[np.full(len(self.channels), inlet), water[:, :-1]]
        advection = hydraulic.mass_kg_s[:, None] * self.liquid.secant_cp(water, upstream)
        diag[self.flow_index.ravel()] += advection.ravel()
        rhs[self.flow_index[:, 0]] += advection[:, 0] * inlet
        ir = np.r_[np.arange(self.dimension), left, right, self.flow_index[:, 1:].ravel()]
        jc = np.r_[np.arange(self.dimension), right, left, self.flow_index[:, :-1].ravel()]
        data = np.r_[diag, -g, -g, -advection[:, 1:].ravel()]
        matrix = coo_matrix((data, (ir, jc)), shape=(self.dimension, self.dimension)).tocsc()
        return matrix, rhs, hydraulic

    def advance(self, old, losses, dt, inlet=38., balancing=True):
        if dt <= 0:
            raise ValueError("The positive integration step is specified in seconds.")
        s = old.solid.copy()
        w = old.water.copy()
        for k in range(35):
            matrix, rhs, hydraulic = self.linearize(old, s, w, inlet, losses, dt, balancing)
            z = spsolve(matrix, rhs)
            fs, fw = z[:self.mesh.n], z[self.mesh.n:].reshape(w.shape)
            residual = max(abs(fs - s).max(), abs(fw - w).max())
            if residual < 2e-7:
                break
            weight = .7 if residual > 8. else 1.
            s += weight * (fs - s)
            w += weight * (fw - w)
        else:
            raise ArithmeticError("Nonlinear solid-fluid enthalpy iteration failed.")
        state = ThermalState(fs, fw, old.elapsed + dt)
        solid_gain = float(self.mesh.specific_storage(old.solid, fs) @ (fs - old.solid))
        water_gain = float((self.fluid_mass * (self.liquid.enthalpy(fw) - self.liquid.enthalpy(old.water))).sum())
        outlet = float((self.liquid.enthalpy(fw[:, -1]) - self.liquid.enthalpy(inlet)) @ hydraulic.mass_kg_s) * dt
        injected = float(sum(losses) * dt)
        imbalance = injected - solid_gain - water_gain - outlet
        if abs(imbalance) > 2.e-5 + 3.e-6 * max(abs(injected), abs(outlet)):
            raise ArithmeticError(f"Spatial thermal energy balance residual {imbalance:g} J")
        result = EnergyStep(injected, solid_gain, water_gain, outlet, imbalance,
                            hydraulic.hydraulic_watts, hydraulic.mass_kg_s, float(residual), k + 1)
        return state, result

    def at_steady_state(self, losses, inlet=38.):
        state = self.initial(inlet)
        for dt in [30., 300., 1000., 2000.]:
            state, _ = self.advance(state, losses, dt, inlet)
        return state


def transfer_impedance(module, initial, times_s, high_side_watts, inlet):
    state = initial
    current = 0.
    rows = []
    for t in times_s:
        state, ledger = module.advance(state, [high_side_watts, 0.], t - current, inlet)
        current = t
        mean = module.mesh.junction_average(state.solid)
        high, low = mean[:2].mean(), mean[2:].mean()
        rows.append((t, (high - inlet) / high_side_watts, (low - inlet) / high_side_watts,
                     float(module.mesh.junction_peak(state.solid).max()), ledger.closure_J))
    return np.asarray(rows), state
