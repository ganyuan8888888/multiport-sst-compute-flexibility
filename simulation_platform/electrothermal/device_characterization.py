"""Read native vector paths from the retained Wolfspeed revision-four datasheet.

The axis rectangles, figure numbers and series identities refer to this exact PDF.
Plot curves are sampled along the original Bezier segments. Numeric table anchors
are checked separately. A revision mismatch stops extraction.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import fitz
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid
from inputs import DATA, OUT


@dataclass(frozen=True)
class AxisMap:
    left: float
    bottom: float
    right: float
    top: float
    x0: float
    x1: float
    y0: float
    y1: float
    logx: bool = False
    logy: bool = False

    def physical(self, points):
        tx = (points[:, 0] - self.left) / (self.right - self.left)
        ty = (self.bottom - points[:, 1]) / (self.bottom - self.top)
        def scale(t, a, b, log):
            if log:
                return np.exp(np.log(a) + t * np.log(b / a))
            return a + t * (b - a)
        return np.c_[scale(tx, self.x0, self.x1, self.logx),
                     scale(ty, self.y0, self.y1, self.logy)]


def read_curve(drawing, axis):
    vertices = []
    for item in drawing["items"]:
        if item[0] == "c":
            p = np.array([[q.x, q.y] for q in item[1:5]])
            t = np.linspace(0., 1., 9)[:, None]
            coords = (1 - t)**3 * p[0] + 3 * t * (1 - t)**2 * p[1]
            coords += 3 * t**2 * (1 - t) * p[2] + t**3 * p[3]
        elif item[0] == "l":
            coords = np.array([[q.x, q.y] for q in item[1:3]])
        else:
            raise ValueError("Expected a line or cubic path in an identified series.")
        vertices.extend(coords)
    physical = axis.physical(np.asarray(vertices))
    physical = physical[np.argsort(physical[:, 0], kind="stable")]
    x, ix = np.unique(physical[:, 0], return_index=True)
    if len(x) < 5:
        raise ValueError("Curve has insufficient distinct physical abscissas.")
    return x, physical[ix, 1]


def frame(drawings, idx, x0, x1, y0, y1, logx=False, logy=False):
    r = drawings[idx]["rect"]
    return AxisMap(r.x0, r.y1, r.x1, r.y0, x0, x1, y0, y1, logx, logy)


def extract(path=DATA / "wolfspeed.pdf"):
    doc = fitz.open(path)
    revision = doc[1].get_text()
    if "Rev. 4, June 2026" not in revision or "CAB008A12GM3" not in revision:
        raise ValueError("Allowlisted axis maps require CAB008A12GM3 revision 4.")
    p4, p5, p6 = [doc[i].get_drawings() for i in (3, 4, 5)]
    curves = {}
    axes = frame(p4, 93, 0., 300., .8, 2.)
    amps = np.linspace(0., 300., 301)
    resistance = []
    for idx in (96, 97, 98, 99, 100, 101):
        x, y = read_curve(p4[idx], axes)
        resistance.append(np.interp(amps, x, y))
    curves.update(rds_I_A=amps, rds_T_C=[-40., 25., 100., 125., 150., 175.],
                  rds_normalized=np.asarray(resistance))
    series = {}
    axes = frame(p4, 26, -50., 200., 0., 2.)
    x, y = read_curve(p4[29], axes)
    curves.update(rtemp_C=x, rtemp_pu=y)
    amps = np.arange(25., 301.)
    for v, border, indices, upper in ((600, 27, [30, 31, 32, 33], 8.),
                                      (800, 40, [43, 44, 45, 46], 12.)):
        axes = frame(p5, border, 0., 350., 0., upper)
        for kind, idx in zip(("off", "on", "total", "rr"), indices):
            x, y = read_curve(p5[idx], axes)
            series[f"E{kind}_{v}_J"] = np.interp(amps, x, y) * 1e-3
    curves.update(current_A=amps, **series)
    axes = frame(p6, 31, 0., 175., 0., 5.)
    temp = np.linspace(25., 150., 126)
    for name, idx in (("off", 34), ("on", 35), ("total", 36)):
        x, y = read_curve(p6[idx], axes)
        curves["temp_" + name] = np.interp(temp, x, y) / np.interp(25., x, y)
    curves["energy_T_C"] = temp
    axes = frame(p6, 42, 0., 12., 0., 12.)
    rg = np.linspace(0., 10., 101)
    for name, idx in (("off", 45), ("on", 46), ("total", 47)):
        x, y = read_curve(p6[idx], axes)
        curves["rg_" + name] = np.interp(rg, x, y) / np.interp(1.5, x, y)
    curves["gate_R_ohm"] = rg
    # Fig. 9 has grid lines at 0.01, 0.1, 1 and 10 nF; the frame top is not a full decade.
    axes = AxisMap(p5[66]["rect"].x0, p5[66]["rect"].y0, p5[66]["rect"].x1,
                   p5[62]["rect"].y0, 0., 1200., .01, 10., False, True)
    vs = np.unique(np.r_[0., np.geomspace(.03, 1200., 1250)])
    for name, idx in (("Ciss", 67), ("Coss", 68), ("Crss", 69)):
        x, y = read_curve(p5[idx], axes)
        curves[name + "_F"] = np.interp(vs, x, y) * 1e-9
    curves["cap_V"] = vs
    curves["charge_C"] = cumulative_trapezoid(curves["Coss_F"], vs, initial=0.)
    curves["energy_oss_J"] = cumulative_trapezoid(vs * curves["Coss_F"], vs, initial=0.)
    axes = frame(p6, 9, 1e-6, 10., 1e-3, 1., True, True)
    x, y = read_curve(p6[16], axes)
    time = np.geomspace(1.05e-6, 10., 241)
    curves["thermal_time_s"] = time
    curves["thermal_single_K_W"] = np.interp(np.log(time), np.log(x), y)
    axes = frame(p5, 8, 0., 8., 0., 300.)
    # Figure 7 body diode inverse V(I), sorted warm/cold order at fixed current.
    drain = np.arange(1., 301.)
    vd = []
    for idx in (11, 12, 13, 14, 15, 16, 17, 18):
        voltage, current = read_curve(p5[idx], axes)
        order = np.argsort(current)
        vd.append(np.interp(drain, current[order], voltage[order]))
    vd = np.asarray(vd)
    # Annotations identify the colder curves on the right of the diagram.
    order = np.argsort(vd[:, 149])[::-1]
    curves.update(diode_A=drain, diode_T_C=[-40, -25, 0, 25, 100, 125, 150, 175],
                  diode_V=vd[order])
    curves["source_sha256"] = sha256(path.read_bytes()).hexdigest()
    doc.close()
    return curves


@dataclass
class FosterFit:
    resistance: np.ndarray
    tau: np.ndarray
    relative_rms: float
    relative_max: float


def foster_fit(time, impedance, poles=7, reference=.177):
    time = np.asarray(time)
    data = np.asarray(impedance)
    def physical(param):
        # Log-space positive residues; enforce the measured DC thermal resistance exactly.
        raw = np.r_[param[:poles - 1], 0.]
        weights = np.exp(raw - np.max(raw))
        r = reference * weights / weights.sum()
        tau = np.exp(param[poles - 1:])
        return r, tau
    def residual(param):
        r, tau = physical(param)
        prediction = -np.expm1(-time[:, None] / tau) @ r
        return np.log(prediction) - np.log(data)
    tau0 = np.geomspace(2e-6, .055, poles)
    rd = np.interp(tau0, time, data)
    weights = np.maximum(.001, np.diff(np.r_[0., rd]))
    guess = np.r_[np.log(weights[:-1] / weights[-1]), np.log(tau0)]
    lower = np.r_[np.full(poles - 1, -14.), np.full(poles, np.log(5e-8))]
    upper = np.r_[np.full(poles - 1, 14.), np.full(poles, np.log(1.0))]
    fit = least_squares(residual, guess, bounds=(lower, upper), xtol=3e-12,
                        ftol=3e-12, gtol=3e-12, max_nfev=1800)
    if not fit.success:
        raise RuntimeError("Foster identification did not converge.")
    r, tau = physical(fit.x)
    order = np.argsort(tau)
    relative = np.expm1(residual(fit.x))
    return FosterFit(r[order], tau[order], float(np.sqrt(np.mean(relative**2))), float(max(abs(relative))))


def calibrate():
    values = extract()
    fit = foster_fit(values["thermal_time_s"], values["thermal_single_K_W"])
    values.update(foster_K_W=fit.resistance, foster_s=fit.tau,
                  foster_fitted_relative_rms=fit.relative_rms, foster_fitted_relative_max=fit.relative_max)
    # The tabulated 25 C / 600 V / 150 A values have separate printed precision.
    i = int(150 - 25)
    if abs(values["Eon_600_J"][i] - .0030) > .00013 or abs(values["Eoff_600_J"][i] - .00026) > .000055:
        raise ArithmeticError("Vector calibration disagrees with the switching table.")
    if abs(np.interp(800., values["cap_V"], values["Coss_F"]) - .56e-9) > .07e-9:
        raise ArithmeticError("Coss at 800 V disagrees with the characteristics table.")
    np.savez_compressed(OUT / "device_curves.npz", **values)
    return values


if __name__ == "__main__":
    v = calibrate()
    print("Foster time constants (s)", v["foster_s"])
    print("Thermal curve relative RMS / peak",
          v["foster_fitted_relative_rms"], v["foster_fitted_relative_max"])
