"""Exact first and second derivatives for local joint electrical/compute control.

This single module describes one coupled four-winding transformer in normalized
decision coordinates. Neither time samples nor physical copies of identical cells
are expanded into source. Harmonic order and perturbation frequency are numeric
inputs. Positive and negative sidebands must both be supplied to the copper metric.
"""
from pathlib import Path
import os
import sys
import numpy as np

from study_paths import ROOT, derivative_library

import casadi as ca
from electrical import B, C, CELLS, FS, KI, KP, TAUL, TAUS, VDC, R_WIND

NX = 22
NP = 20
OUTPUT = ("port_A_balance", "port_B_balance", "port_C_balance", "task_balance", "storage_balance",
          "afe_squared_margin", "return_minor_1", "return_minor_2", "return_minor_3",
          "voltage_A_squared", "voltage_B_squared", "voltage_C_squared",
          "primary_sideband_loss", "winding_A_sideband_loss", "winding_B_sideband_loss",
          "winding_C_sideband_loss", "aggregate_ripple_squared", "battery_A_squared",
          "battery_B_squared", "battery_C_squared")


def add(*values):
    return sum(v[0] for v in values), sum(v[1] for v in values)


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def mul(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def scale(a, factor):
    return a[0] * factor, a[1] * factor


def conj(a):
    return a[0], -a[1]


def square(a):
    return a[0]**2 + a[1]**2


def divide(a, b):
    return scale(mul(a, conj(b)), 1. / square(b))


def expi(phase):
    return ca.cos(phase), ca.sin(phase)


def determinant(mat):
    a, b, c = mat
    return add(mul(a[0], sub(mul(b[1], c[2]), mul(b[2], c[1]))),
               mul(a[1], sub(mul(b[2], c[0]), mul(b[0], c[2]))),
               mul(a[2], sub(mul(b[0], c[1]), mul(b[1], c[0]))))


def phasor_solve(mat, vector):
    det = determinant(mat)
    solution = []
    for col in range(3):
        modified = [[vector[i] if j == col else mat[i][j] for j in range(3)] for i in range(3)]
        solution.append(divide(determinant(modified), det))
    return solution


def magnetic_map(phase, voltage):
    full_v = [VDC] + list(voltage)
    full_phi = [0.] + list(phase)
    power = []
    dphase = [[0.] * 3 for _ in range(3)]
    dvoltage = [[0.] * 3 for _ in range(3)]
    for i in range(1, 4):
        di = 0.
        for j in range(4):
            if i == j:
                continue
            gain = -CELLS * B[i, j] / (2 * np.pi * FS)
            difference = full_phi[i] - full_phi[j]
            law = difference * (1. - ca.fabs(difference) / np.pi)
            tangent = 1. - 2 * ca.fabs(difference) / np.pi
            di += gain * full_v[j] * law
            dphase[i - 1][i - 1] += gain * full_v[j] * tangent
            if j:
                dphase[i - 1][j - 1] -= gain * full_v[j] * tangent
                dvoltage[i - 1][j - 1] += gain * law
        power.append(full_v[i] * di)
    return power, dphase, dvoltage


def nodal_system(voltage, power, battery, f, j, g):
    omega = 2 * np.pi * f
    controller = [(KP[i], -KI[i] / omega) for i in range(3)]
    load_filter = [divide((1., 0.), (1., omega * TAUL[i])) for i in range(3)]
    battery_filter = [divide((1., 0.), (1., omega * TAUS[i])) for i in range(3)]
    source = [[(0., 0.)] * 3 for _ in range(3)]
    total = [[(0., 0.)] * 3 for _ in range(3)]
    for i in range(3):
        y_load = add(scale(load_filter[i], -power[i] / voltage[i]**2),
                     scale(battery_filter[i], battery[i] / voltage[i]**2))
        for k in range(3):
            entry = add((-g[i][k], omega * C[i] if i == k else 0.),
                        scale(controller[k], j[i][k]))
            source[i][k] = entry
            total[i][k] = add(entry, y_load) if i == k else entry
    return source, total, load_filter, battery_filter, controller


def robust_return_minors(source, total, mu):
    # Sigma_min(Ys^-1 Y) >= mu iff YY* - mu^2 YsYs* is positive semidefinite.
    # Positive leading minors are used on this strict operating branch.
    diag = [ca.sqrt(sum(square(s) for s in row)) for row in source]
    matrix = []
    for i in range(3):
        row = []
        for j in range(3):
            value = add(*[sub(mul(total[i][k], conj(total[j][k])),
                              scale(mul(source[i][k], conj(source[j][k])), mu**2))
                          for k in range(3)])
            row.append(scale(value, 1. / (diag[i] * diag[j])))
        matrix.append(row)
    d1 = matrix[0][0][0]
    d2 = d1 * matrix[1][1][0] - square(matrix[0][1])
    return [d1, d2, determinant(matrix)[0]]


def sideband(phase, voltage, voltage_response, phase_response, frequency, order):
    angles = [0.] + list(phase)
    vdc = [VDC] + list(voltage)
    dv = [(0., 0.)] + voltage_response
    da = [(0., 0.)] + phase_response
    wave = []
    for i in range(4):
        base = mul((0., -2 * vdc[i] / (np.pi * order)), expi(-order * angles[i]))
        perturb = add(scale(dv[i], 1. / vdc[i]), mul((0., -order), da[i]))
        wave.append(mul(base, perturb))
    currents = []
    for i in range(4):
        applied = add(*[scale(wave[j], B[i, j]) for j in range(4)])
        currents.append(mul(applied, (0., -1. / (2 * np.pi * (order * FS + frequency)))))
    return currents


def expressions(x, a):
    phase = [x[i] for i in range(3)]
    volts = [VDC + 20 * x[i + 3] for i in range(3)]
    delays = [x[i + 6] * .08 for i in range(3)]
    command = [(25000. * x[9 + i], 25000. * x[12 + i]) for i in range(3)]
    qvar = 1e6 * x[15]
    # Shift units represent two eight-GPU server equivalents at each port.
    load = [a[i] + 2 * a[17 + i] * x[16 + i] for i in range(3)]
    mean_b = [a[3 + i] + 25000. * x[19 + i] for i in range(3)]
    f = a[6]
    harmonic = a[13]
    mu = a[14]
    v_pcc = a[15]
    loss_reference = a[16]
    ls = [mul((a[7 + i], a[10 + i]), expi(-2 * np.pi * f * delays[i])) for i in range(3)]
    delivered, j, g = magnetic_map(phase, volts)
    source, total, lf, bf, control = nodal_system(volts, load, mean_b, f, j, g)
    rhs = [scale(sub(mul(bf[i], command[i]), mul(lf[i], ls[i])), 1. / volts[i]) for i in range(3)]
    vr = phasor_solve(total, rhs)
    pr = [scale(mul(control[i], vr[i]), -1.) for i in range(3)]
    up = sideband(phase, volts, vr, pr, f, harmonic)
    down = sideband(phase, volts, vr, pr, f, -harmonic)
    loss = [CELLS * R_WIND[i] * (square(up[i]) + square(down[i])) for i in range(4)]
    imbalance = [(delivered[i] - load[i] + mean_b[i]) / 1e5 for i in range(3)]
    pg = sum(delivered) + loss_reference
    apparent = 1. - (pg**2 + qvar**2) / (1.25e6 * v_pcc)**2
    supported = [mul(bf[i], command[i]) for i in range(3)]
    grid_ripple = add(*[sub(ls[i], supported[i]) for i in range(3)])
    return ca.vertcat(*(imbalance + [sum(x[i] for i in range(16, 19)), sum(x[i] for i in range(19, 22)),
                                     apparent] + robust_return_minors(source, total, mu) +
                         [square(v) for v in vr] + loss + [square(grid_ripple) / 1e8] +
                         [square(p) / 1e8 for p in supported]))


def make_functions():
    x = ca.SX.sym("decision", NX)
    parameter = ca.SX.sym("conditions", NP)
    multiplier = ca.SX.sym("multiplier", len(OUTPUT))
    y = expressions(x, parameter)
    kwargs = dict(cse=True)
    value = ca.Function("port_value", [x, parameter], [y], kwargs)
    jacobian = ca.Function("port_first", [x, parameter], [ca.jacobian(y, x)], kwargs)
    scalar = ca.dot(multiplier, y)
    curvature = ca.triu(ca.hessian(scalar, x)[0])
    hessian = ca.Function("port_second", [x, parameter, multiplier], [curvature], kwargs)
    return value, jacobian, hessian


def load_native():
    dll = derivative_library()
    if not dll.is_file():
        raise FileNotFoundError("Generate the operating-point derivative library first.")
    # The native Windows plugin loader uses an ANSI path. Python handles the
    # original Unicode project directory while the DLL opens by its ASCII name.
    current = os.getcwd()
    try:
        os.chdir(dll.parent)
        return tuple(ca.external(n, "./" + dll.name) for n in
                     ("port_value", "port_first", "port_second"))
    finally:
        os.chdir(current)
