"""Conforming finite volumes for two multi-die switch positions and a common cold plate."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    density: float
    cp25: float
    cp_per_kelvin: float
    k25: float
    k_exponent: float

    def properties(self, temperature):
        ratio = (np.asarray(temperature) + 273.15) / 298.15
        k = self.k25 * ratio**self.k_exponent
        c = self.cp25 + self.cp_per_kelvin * (temperature - 25.)
        if np.min(k) <= 0. or np.min(c) <= 0.:
            raise ValueError(f"Nonpositive thermal property for {self.name}")
        return k, c


COPPER = Material("copper", 8960., 385., .115, 390., -.14)
ALN = Material("aluminium nitride", 3260., 740., .72, 170., -1.05)
SOLDER = Material("solder", 7400., 225., .16, 44., -.26)
SIC = Material("silicon carbide", 3210., 710., .75, 330., -1.30)
TIM = Material("thermal interface", 3000., 850., .28, 3.5, -.14)


@dataclass(frozen=True)
class Layer:
    name: str
    thickness_mm: float
    material: Material
    slices: int
    under_die_only: bool = False


@dataclass(frozen=True)
class Die:
    position: int
    x_mm: float
    y_mm: float
    width_mm: float = 4.
    height_mm: float = 4.

    def cover(self, x, y):
        return (abs(x - self.x_mm) < self.width_mm / 2.) & (abs(y - self.y_mm) < self.height_mm / 2.)


def segment_edges(required, target):
    base = np.array(sorted(set(round(float(v), 8) for v in required)))
    if np.any(np.diff(base) <= 0.) or target <= 0.:
        raise ValueError("Grid boundaries must increase.")
    pieces = []
    for l, r in zip(base[:-1], base[1:]):
        n = max(1, int(np.ceil((r - l) / target - 1e-10)))
        pieces.append(np.linspace(l, r, n, endpoint=False))
    return np.r_[np.concatenate(pieces), base[-1]] * .001


class PackageMesh:
    def __init__(self, refine=1, tim_mm=.07):
        if refine not in (1, 2, 3):
            raise ValueError("Mesh refinement must be 1, 2 or 3.")
        # Two parallel die per switch position; design geometry, not a vendor die map.
        self.dies = [Die(0, 7., 6.), Die(0, 7., 14.), Die(1, 19., 6.), Die(1, 19., 14.)]
        length, width = 26., 20.
        xs, ys = [0., length], [0., 5., 10., 15., width]
        for die in self.dies:
            xs.extend([die.x_mm - die.width_mm / 2., die.x_mm + die.width_mm / 2.])
            ys.extend([die.y_mm - die.height_mm / 2., die.y_mm + die.height_mm / 2.])
        self.xf = segment_edges(xs, 2.5 / refine)
        self.yf = segment_edges(ys, 2.5 / refine)
        self.layers = [Layer("cold plate wall", 1.4, COPPER, 1),
                       Layer("TIM", tim_mm, TIM, 1),
                       Layer("baseplate", 2.2, COPPER, 2),
                       Layer("substrate attach", .12, SOLDER, 1),
                       Layer("lower DBC copper", .30, COPPER, 1),
                       Layer("DBC ceramic", .63, ALN, 1),
                       Layer("upper DBC copper", .30, COPPER, 1),
                       Layer("die attach", .065, SOLDER, 1, True),
                       Layer("SiC", .18, SIC, 2, True)]
        self.zf = [0.]
        layer_number = []
        for k, layer in enumerate(self.layers):
            nz = layer.slices + (refine - 1 if layer.name in ("baseplate", "DBC ceramic", "SiC") else 0)
            for _ in range(nz):
                self.zf.append(self.zf[-1] + layer.thickness_mm * .001 / nz)
                layer_number.append(k)
        self.zf = np.asarray(self.zf)
        layer_number = np.asarray(layer_number)
        self.dx, self.dy, self.dz = map(np.diff, (self.xf, self.yf, self.zf))
        self.x, self.y, self.z = ((b[1:] + b[:-1]) / 2. for b in (self.xf, self.yf, self.zf))
        xx, yy = np.meshgrid(self.x * 1000., self.y * 1000., indexing="ij")
        ownership = np.full(xx.shape, -1)
        for j, die in enumerate(self.dies):
            cells = die.cover(xx, yy)
            if not cells.any() or np.any(ownership[cells] != -1):
                raise ValueError("Empty or overlapping switch footprint.")
            ownership[cells] = j
        valid = np.ones((*xx.shape, len(self.z)), bool)
        for k, layer in enumerate(layer_number):
            if self.layers[layer].under_die_only:
                valid[:, :, k] = ownership >= 0
        self.index = np.full(valid.shape, -1, int)
        self.index[valid] = np.arange(valid.sum())
        self.i, self.j, self.k = np.where(valid)
        self.volume = self.dx[self.i] * self.dy[self.j] * self.dz[self.k]
        self.face = self.dx[self.i] * self.dy[self.j]
        self.layer = layer_number[self.k]
        self.n = int(valid.sum())
        mats = [self.layers[level].material for level in self.layer]
        self.k25 = np.array([m.k25 for m in mats])
        self.k_exponent = np.array([m.k_exponent for m in mats])
        self.cp25 = np.array([m.cp25 for m in mats])
        self.cp_slope = np.array([m.cp_per_kelvin for m in mats])
        self.mass = self.volume * np.array([m.density for m in mats])
        self.die_id = ownership[self.i, self.j]
        self.emitter = (self.k == len(self.z) - 1) & (self.die_id >= 0)
        self.die_weights = np.zeros((self.n, len(self.dies)))
        for j in range(len(self.dies)):
            mask = self.emitter & (self.die_id == j)
            self.die_weights[mask, j] = self.face[mask] / self.face[mask].sum()
        self.bottom = np.flatnonzero(self.k == 0)
        self.make_faces()
        self.check_geometry()

    def make_faces(self):
        start, end, area, half0, half1 = [], [], [], [], []
        spans = [self.dx, self.dy, self.dz]
        coords = [self.i, self.j, self.k]
        for axis in range(3):
            upper = [slice(None)] * 3
            lower = [slice(None)] * 3
            upper[axis] = slice(1, None)
            lower[axis] = slice(None, -1)
            left = self.index[tuple(lower)]
            right = self.index[tuple(upper)]
            live = (left >= 0) & (right >= 0)
            l, r = left[live], right[live]
            d0 = spans[axis][coords[axis][l]]
            d1 = spans[axis][coords[axis][r]]
            start.append(l)
            end.append(r)
            area.append(self.volume[l] / d0)
            half0.append(.5 * d0)
            half1.append(.5 * d1)
        self.start, self.end = np.concatenate(start), np.concatenate(end)
        self.area = np.concatenate(area)
        self.h0, self.h1 = np.concatenate(half0), np.concatenate(half1)
        # Contact conductance at TIM metallic interfaces (m² K/W), engineering assumption.
        pair = np.sort(np.c_[self.layer[self.start], self.layer[self.end]], axis=1)
        self.contact = np.where(((pair[:, 0] == 0) & (pair[:, 1] == 1)) |
                                ((pair[:, 0] == 1) & (pair[:, 1] == 2)), 7.e-6, 0.)

    def check_geometry(self):
        nominal = sum(d.width_mm * d.height_mm * 1e-6 for d in self.dies)
        if not np.isclose(self.face[self.emitter].sum(), nominal):
            raise ArithmeticError("Die footprint changed with grid resolution.")
        if not np.isclose(self.face[self.bottom].sum(), self.xf[-1] * self.yf[-1]):
            raise ArithmeticError("Incomplete wetted wall projection.")
        if np.max(abs(self.die_weights.sum(axis=0) - 1.)) > 2e-13:
            raise ArithmeticError("Die source weights do not preserve injected power.")
        if np.min(self.area) <= 0. or len(self.start) != len(np.unique(self.start * self.n + self.end)):
            raise ArithmeticError("Invalid finite-volume connectivity.")

    def transport(self, t):
        ratio = (t + 273.15) / 298.15
        k = self.k25 * ratio**self.k_exponent
        return self.area / (self.h0 / k[self.start] + self.contact + self.h1 / k[self.end])

    def specific_storage(self, previous, current):
        return self.mass * (self.cp25 + self.cp_slope * ((previous + current) / 2. - 25.))

    def junction_average(self, temp):
        return self.die_weights.T @ temp

    def junction_peak(self, temp):
        return np.array([temp[self.emitter & (self.die_id == j)].max() for j in range(len(self.dies))])

    def sheet(self, t, layer, upper=True):
        mask = self.layer == layer
        level = self.k[mask].max() if upper else self.k[mask].min()
        ids = self.index[:, :, level]
        return np.where(ids >= 0, t[np.maximum(ids, 0)], np.nan)
