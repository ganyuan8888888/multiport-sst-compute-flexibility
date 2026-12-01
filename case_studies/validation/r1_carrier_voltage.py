"""Carrier-averaged bus voltage from quantized switching intervals and winding charge."""
import numpy as np
import pandas as pd
from scipy.io import loadmat
from bus_integrator import njit
from electrical import FS, VDC, L, R_WIND, C, CELLS, KP, KI, TAUL, TAUS
from inputs import OUT

TICKS = 500
DT = 1. / (FS * TICKS)
DEAD = 120e-9 * FS
INVERSE_L = np.linalg.inv(L)


@njit(cache=True)
def carrier_map(initial, max_ticks, n_carriers=240):
    """Free prediction; only initial conditions, fixed plant constants and load commands are inputs."""
    winding = initial[5:9].copy()
    voltage = np.full(3, VDC)
    task_i = initial[9:12] / (CELLS * VDC)
    store_i = initial[12:15] / (CELLS * VDC)
    delayed_voltage = voltage.copy()
    commutation_memory = np.zeros(4)
    integral = np.zeros(3)
    direction = np.empty((TICKS, 4))
    blank = np.empty((TICKS, 4), dtype=np.bool_)
    avg = np.zeros((n_carriers, 3))
    intervals = 0
    for k in range(n_carriers):
        err = VDC - delayed_voltage
        raw_phase = initial[2:5] + KP * err + KI * integral
        clipped = np.minimum(.85, np.maximum(-.85, raw_phase))
        integral += (err + (clipped - raw_phase) / KP) / FS
        delayed_voltage = voltage.copy()
        phase = np.zeros(4)
        phase[1:] = clipped / (2 * np.pi)
        for tick in range(TICKS):
            position = (tick / TICKS - phase) % 1.
            direction[tick] = np.where(position < .5, 1., -1.)
            blank[tick] = (position < DEAD) | ((position >= .5) & (position < .5 + DEAD))
        load = initial[9:12] if k < 70 else initial[15:18]
        battery = initial[12:15] if k < 70 else initial[18:21]
        tick = 0
        while tick < TICKS:
            gate = direction[tick].copy()
            end = tick + 1
            if np.any(blank[tick]):
                for port in range(4):
                    if blank[tick, port]:
                        gate[port] = -np.sign(commutation_memory[port])
            else:
                # Aggregate uninterrupted conduction. Dead-time samples keep their
                # one-clock current memory and are always considered separately.
                while end < min(TICKS, tick + max_ticks):
                    if np.any(blank[end]) or np.any(direction[end] != gate):
                        break
                    end += 1
            h = (end - tick) * DT
            bridge = np.empty(4)
            bridge[0] = VDC
            bridge[1:] = voltage
            slope = INVERSE_L @ (gate * bridge - R_WIND * winding)
            v_slope = CELLS / C * (-gate[1:] * winding[1:] - task_i + store_i)
            bridge[1:] += h * .5 * v_slope
            mid_slope = INVERSE_L @ (gate * bridge - R_WIND * (winding + .5*h*slope))
            curvature = (mid_slope - slope) / h
            winding_charge = h * (winding + h*(.5*slope + h*curvature/3.))
            # Exact first-order load and storage current integrals with voltage
            # held at its midpoint, including the energy drawn during each edge.
            load_target = load / (CELLS * np.maximum(bridge[1:], 480.))
            batt_target = battery / (CELLS * np.maximum(bridge[1:], 480.))
            load_fraction = -np.expm1(-h/TAUL)
            batt_fraction = -np.expm1(-h/TAUS)
            load_charge = h*load_target + (task_i-load_target)*TAUL*load_fraction
            batt_charge = h*batt_target + (store_i-batt_target)*TAUS*batt_fraction
            dv = CELLS/C * (-gate[1:]*winding_charge[1:] - load_charge + batt_charge)
            # Integrate the voltage itself as a quadratic within the carrier.
            avg[k] += (end-tick)/TICKS * (voltage + dv/3. + h*v_slope/6.)
            age = (end-tick-1)*DT
            commutation_memory = winding + age*(slope + age*curvature)
            winding += h*mid_slope
            voltage += dv
            task_i += (load_target-task_i)*load_fraction
            store_i += (batt_target-store_i)*batt_fraction
            intervals += 1
            tick = end
    return avg, intervals


def independent_means(case, solver_ns):
    matrix = loadmat(OUT / f"metered_carrier_{case}_{solver_ns:03d}ns.mat", variable_names=["output"])["output"]
    if matrix.shape[0] != 240*TICKS + 1 or np.max(abs(matrix[:,0]-np.arange(len(matrix))*DT)) > 1e-12:
        raise ValueError("Simscape observation clock")
    # Only outputs at the three voltage sensors are used, and only for scoring.
    meter = matrix[:,5:8]
    return (.5*(meter[1:]+meter[:-1])).reshape(240, TICKS, 3).mean(1)


def run():
    traces, stats = {}, []
    issued = np.load(OUT / "r20_metered_validation.npz")
    for case in (1, 2):
        init = np.loadtxt(OUT / f"closed_init_{case}.csv", delimiter=",")
        coarse, _ = carrier_map(init, 40)
        pred, count = carrier_map(init, 20)
        check, _ = carrier_map(init, 10)
        if np.max(abs(check-pred)) > .001:
            raise ArithmeticError("Carrier mean refinement exceeds 1 mV")
        truth = independent_means(case, 25)
        truth50 = independent_means(case, 50)
        old = issued[f"case{case}_mean"]
        if not np.allclose(old[:,1:4], truth, rtol=0., atol=1e-10):
            raise ValueError("Issued reference and carrier grid differ")
        traces[f"case{case}"] = np.column_stack([old[:,0], truth, pred, old[:,10:13], check, truth50])
        for p, name in enumerate("ABC"):
            errors = pred[:,p] - truth[:,p]
            scale = np.linalg.norm(truth[:,p] - VDC)
            stats.append(dict(case=case, port=name, samples=len(truth), subintervals=count,
                MAE_V=np.mean(abs(errors)), RMSE_V=np.sqrt(np.mean(errors**2)),
                max_abs_V=np.max(abs(errors)), relative_percent=100*np.linalg.norm(errors)/scale,
                reference_rms_V=scale/np.sqrt(len(truth)), refinement_40_to_20_V=np.max(abs(coarse[:,p]-pred[:,p])),
                refinement_20_to_10_V=np.max(abs(pred[:,p]-check[:,p])),
                reference_50_to_25_V=np.max(abs(truth50[:,p]-truth[:,p]))))
    np.savez_compressed(OUT / "r1_voltage_carrier_pairs.npz", **traces)
    df = pd.DataFrame(stats)
    df.to_csv(OUT / "r1_voltage_by_port.csv", index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
