"""Mass-conserving parallel-channel cold plate and its thermo-hydraulic closure."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Liquid:
    # Engineering water-property knots at ambient pressure. Interpolation is
    # limited to an entirely liquid operating range for this design experiment.
    knots = np.array([10., 20., 30., 40., 50., 60., 70., 80., 90.])
    density = np.array([999.7, 998.2, 995.7, 992.2, 988.1, 983.2, 977.8, 971.8, 965.3])
    cp = np.array([4192., 4182., 4178., 4179., 4181., 4185., 4190., 4197., 4205.])
    viscosity = 1.e-3 * np.array([1.307, 1.002, .7975, .6532, .5471, .4660, .4040, .3540, .3150])
    conduction = np.array([.580, .598, .615, .631, .643, .654, .662, .670, .675])

    def fields(self, t):
        kel = np.asarray(t)
        if np.any(kel < self.knots[0]) or np.any(kel > self.knots[-1]):
            raise ValueError("Liquid temperature outside single-phase material table.")
        return tuple(np.interp(kel, self.knots, a)
                     for a in (self.density, self.cp, self.viscosity, self.conduction))

    def enthalpy(self, t):
        temp = np.asarray(t)
        if np.any(temp < self.knots[0]) or np.any(temp > self.knots[-1]):
            raise ValueError("Coolant enthalpy outside its material range.")
        static = np.r_[0., np.cumsum(np.diff(self.knots) * (self.cp[:-1] + self.cp[1:]) / 2)]
        i = np.clip(np.searchsorted(self.knots, temp, side="right") - 1, 0, len(self.knots) - 2)
        d = temp - self.knots[i]
        slope = np.diff(self.cp)[i] / np.diff(self.knots)[i]
        return static[i] + d * (self.cp[i] + .5 * slope * d)

    def secant_cp(self, t1, t0):
        d = np.asarray(t1) - np.asarray(t0)
        nearly = abs(d) < 1.e-5
        local = np.interp((np.asarray(t0) + t1) / 2., self.knots, self.cp)
        return np.divide(self.enthalpy(t1) - self.enthalpy(t0), d,
                         out=np.asarray(local).copy(), where=~nearly)


@dataclass(frozen=True)
class Channel:
    width: float
    depth: float
    length: float
    inlet_k: float
    exit_k: float
    roughness: float = 3e-6

    def __post_init__(self):
        if min(self.width, self.depth, self.length) <= 0. or self.roughness < 0.:
            raise ValueError("Invalid rectangular channel.")

    @property
    def area(self):
        return self.width * self.depth

    @property
    def hydraulic_diameter(self):
        return 2. * self.width * self.depth / (self.width + self.depth)

    @property
    def aspect(self):
        return min(self.width, self.depth) / max(self.width, self.depth)

    def laminar_fre(self):
        a = self.aspect
        # Darcy friction convention for a rectangular duct.
        return 96. * np.polynomial.polynomial.polyval(a, [1., -1.3553, 1.9467, -1.7012, .9564, -.2537])

    def friction(self, reynolds):
        re = np.maximum(np.asarray(reynolds), 1.e-8)
        lam = self.laminar_fre() / re
        # Haaland turbulent friction factor, smoothly blended through transition.
        turb = (-1.8 * np.log10((self.roughness / (3.7 * self.hydraulic_diameter))**1.11
                                  + 6.9 / np.maximum(re, 2300.)))**-2
        u = np.clip((re - 2300.) / 1700., 0., 1.)
        return lam + (turb - lam) * u**2 * (3. - 2. * u)

    def pressure_drop(self, mass_flow, rho, viscosity):
        velocity = mass_flow / (rho * self.area)
        re = abs(mass_flow) * self.hydraulic_diameter / (viscosity * self.area)
        f = self.friction(re)
        coefficient = self.inlet_k + self.exit_k + f * self.length / self.hydraulic_diameter
        return np.sign(velocity) * coefficient * rho * velocity**2 / 2.

    def heat_transfer(self, mass_flow, temp, axial_position, water):
        _, cp, viscosity, conductivity = water.fields(temp)
        d = self.hydraulic_diameter
        re = abs(mass_flow) * d / (viscosity * self.area)
        pr = cp * viscosity / conductivity
        aspect = self.aspect
        fully = 8.235 * np.polynomial.polynomial.polyval(aspect,
                [1., -2.0421, 3.0853, -2.4765, 1.0578, -.1861])
        graetz = re * pr * d / np.maximum(axial_position, d / 4.)
        developing = (fully**3 + (1.86 * np.cbrt(graetz))**3)**(1. / 3.)
        f8 = self.friction(np.maximum(re, 3000.)) / 8.
        turbulent = f8 * np.maximum(re - 1000., 0.) * pr / (
            1. + 12.7 * np.sqrt(f8) * (pr**(2. / 3.) - 1.))
        blend = np.clip((re - 2300.) / 1700., 0., 1.)
        blend = blend**2 * (3. - 2. * blend)
        nusselt = (1. - blend) * developing + blend * turbulent
        return nusselt * conductivity / d, re


@dataclass
class FlowSplit:
    mass_kg_s: np.ndarray
    pressure_pa: float
    hydraulic_watts: float
    max_pressure_residual_pa: float


class ParallelManifold:
    def __init__(self, channels, liquid=None):
        self.channels = list(channels)
        self.liquid = liquid or Liquid()

    def distribute(self, total_kg_s, temperatures):
        if total_kg_s <= 0. or len(temperatures) != len(self.channels):
            raise ValueError("Positive inlet flow and a temperature for each channel are required.")
        rho, _, mu, _ = self.liquid.fields(np.asarray(temperatures))
        def drops(rates):
            return np.asarray([duct.pressure_drop(w, den, visc)
                               for duct, w, den, visc in zip(self.channels, rates, rho, mu)])
        rates = total_kg_s * np.asarray([c.area for c in self.channels])
        rates /= sum(c.area for c in self.channels)
        # Newton split with pressure as a Lagrange multiplier and total mass fixed.
        pressure = float(drops(rates).mean())
        for _ in range(22):
            head = drops(rates)
            error = head - pressure
            if max(abs(error)) < 2e-6 and abs(rates.sum() - total_kg_s) < 1.e-12:
                break
            h = np.maximum(rates * .0001, 1.e-10)
            slope = (drops(rates + h) - drops(rates - h)) / (2. * h)
            conductance = 1. / np.maximum(slope, 1.e-15)
            dp = (total_kg_s - rates.sum() + (error * conductance).sum()) / conductance.sum()
            dq = (dp - error) * conductance
            negative = dq < 0.
            scale = min(1., np.min(-.82 * rates[negative] / dq[negative])) if np.any(negative) else 1.
            rates += dq * scale
            pressure += dp * scale
        else:
            raise ArithmeticError("Rectangular manifold pressure balance did not converge.")
        return FlowSplit(rates, pressure, float(pressure * (rates / rho).sum()),
                         float(np.max(abs(drops(rates) - pressure))))
