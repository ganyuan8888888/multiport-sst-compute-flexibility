"""Run three-phase stack studies at dispatch-selected points; write physical audits."""
import argparse
from dataclasses import replace
import json
from time import perf_counter

import numpy as np

from frontend import CellTolerance, VoltageQuality, FeederInterface
from stack_emt import ReplayCase, simulate
from inputs import OUT


def study_cases(day):
    rating = FeederInterface()
    ratio = np.hypot(day["pg"], day["q"]) / (rating.rated_va / 1000.)
    p = int(np.argmax(ratio))
    j = int(np.argmax(np.max(day["Tj"], axis=1)))
    demand = int(np.argmax(day["seats"].sum(axis=1)))
    return [
        ReplayCase("reactive_headroom", p, VoltageQuality(), CellTolerance(), .020,
                   support_step=-70000.),
        ReplayCase("compute_burst", demand, VoltageQuality(), CellTolerance(), .010,
                   load_step=(11000., 26000., -4000.)),
        ReplayCase("voltage_asymmetry", j, VoltageQuality(negative_sequence=.018,
                   fifth_harmonic=.009, seventh_harmonic=.004, sag_start=.018,
                   sag_end=.033, sag_depth=(.04, .07, .025)), CellTolerance(), .020),
        ReplayCase("secondary_freewheel", 168, VoltageQuality(), CellTolerance(),
                   .020, freewheel_port=1),
    ]


def audit(x, cfg):
    t = x["time"]
    last = t >= max(0., t[-1] - 1. / cfg.frequency)
    e = x["exchange"][-1]
    span = np.ptp(x["vcell"], axis=1)
    return dict(samples=len(t), physical_cells=x["vcell"].shape[1],
                magnetic_currents=x["winding"].shape[1] * x["winding"].shape[2],
                timestep_ns=float(x["dt_s"] * 1e9),
                duration_ms=float(t[-1] * 1000),
                preconditioning_ms=float(x["settle_s"] * 1000),
                feeder_pcc_pu=float(x["pcc_pu"]),
                max_grid_zero_sequence_A=float(np.max(abs(x["igrid"].sum(axis=1)))),
                cell_min_V=float(x["vcell"].min()), cell_max_V=float(x["vcell"].max()),
                maximum_cell_spread_V=float(span.max()),
                bus_min_V=x["bus_min"].min(axis=0).tolist(),
                bus_max_V=x["bus_max"].max(axis=0).tolist(),
                last_line_rms_A=np.sqrt(x["grid_i2"][last & (t > 0)].mean(axis=0)).tolist(),
                peak_winding_A=float(x["winding_peak"].max()),
                energy_closure_J=float(x["balance_J"]), relative_energy_closure=float(x["balance_pu"]),
                grid_energy_J=float(e[0]), load_energy_J=float(e[1]), storage_energy_J=float(e[2]),
                line_copper_J=float(e[3]), frontend_conduction_J=float(e[4]),
                frontend_switching_J=float(e[5]), winding_copper_J=float(e[6]),
                port_conduction_J=float(e[7]), port_switching_J=float(e[8]))


def refinement(a, b):
    if not np.array_equal(a["time"], b["time"]):
        raise ValueError("Output clocks differ in the convergence study.")
    return {key: dict(peak_abs=float(np.max(np.abs(a[key] - b[key]))),
                      rms=float(np.sqrt(np.mean((a[key] - b[key])**2))))
            for key in ("vbus", "vcell", "igrid", "winding")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=.05)
    parser.add_argument("--ns", type=float, default=250.)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--settle", type=float, default=.15)
    parser.add_argument("--cases", nargs="+", type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    day = np.load(OUT / "day_M4.npz")
    cfg = FeederInterface()
    cases = study_cases(day)
    report = {}
    for i in args.cases:
        case = cases[i]
        start = perf_counter()
        out = simulate(case, day, args.duration, args.ns * 1e-9, cfg, args.settle)
        metrics = audit(out, cfg)
        if metrics["max_grid_zero_sequence_A"] > 1e-6:
            raise RuntimeError("Three-wire KCL check failed.")
        if metrics["relative_energy_closure"] > .002:
            raise RuntimeError("Stored-energy and terminal-work ledgers disagree.")
        if args.refine:
            fine = simulate(case, day, args.duration, .5e-9 * args.ns, cfg, args.settle)
            metrics["half_step_differences"] = refinement(out, fine)
            metrics["half_step_balance_J"] = float(fine["balance_J"])
        metrics["wall_seconds"] = perf_counter() - start
        report[case.name] = metrics
        label = f"stack_{case.name}_pcc_{args.duration*1000:g}ms_{args.ns:g}ns"
        np.savez_compressed(OUT / (label + ".npz"), **out)
        (OUT / (label + ".json")).write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print(case.name, metrics["energy_closure_J"], metrics["wall_seconds"], flush=True)
    return report


if __name__ == "__main__":
    main()
