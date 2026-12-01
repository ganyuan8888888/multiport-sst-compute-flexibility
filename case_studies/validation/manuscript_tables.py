"""Rebuild the seven English result tables from the issued numerical records."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from study_paths import OUT

METHODS = ("M1", "M2", "M3", "M4")
NORMAL = (
    ("Total operating cost (USD)", 3), ("Electricity purchase cost (USD)", 3),
    ("Effective computing task completion (%)", 2), ("Inference latency P99 (s)", 3),
    ("Delivered active energy flexibility (kWh)", 2), ("Reactive support capability (kvar)", 2),
    ("Minimum bus voltage (p.u.)", 5), ("Maximum voltage deviation (%)", 3),
    ("Grid power ramp (kW/5 min)", 2), ("Critical-band oscillation energy (kW²·s)", 6),
    ("Maximum port current (A)", 2), ("Minimum dynamic stability margin (s⁻¹)", 3),
    ("Maximum device junction temperature (°C)", 3), ("Accumulated device damage (×10⁻⁴)", 3),
    ("Online solution time (ms)", 1),
)
FAULT = (
    ("Recovery time (s)", 1), ("Computational work recovered by the deadline (%)", 2),
    ("Uncompleted critical work (server·s)", 1), ("Uncommitted work lost (server·s)", 1),
    ("Migrated data (GB)", 2), ("Maximum healthy-port loading (%)", 2),
    ("Minimum post-fault dynamic stability margin (s⁻¹)", 3),
    ("Maximum post-fault junction temperature (°C)", 2),
    ("Post-fault storage reserve (kWh)", 2), ("Additional recovery cost (USD)", 4),
)

def read(name, **kwargs):
    return pd.read_csv(OUT / (name + ".csv"), **kwargs)

def fmt(x, places=3):
    return f"{x:.2e}" if 0 < abs(x) < 0.5 * 10 ** (-places) else f"{x:.{places}f}"

def validation():
    data = read("r1_validation_metrics").set_index("label", verify_integrity=True)
    objects = [
        ("H100 workload power (kW)", "Public H100 measurements", ["H100 eight-GPU node power"]),
        ("B200 workload power (kW)", "Public B200 measurements", ["B200 eight-GPU node power"]),
        ("Port power transfer (W)", "Four-port prototype measurements", ["Four-port transferred power"]),
        ("Winding RMS current (A)", "25 ns switching replay", ["Cycle RMS winding current"]),
        ("Dynamic port voltage (V)", "Independent Simscape simulation", ["Dynamic port voltage"]),
        ("Frequency response magnitude / phase (mV/kW / °)", "Independent frequency injection",
         ["Port response magnitude", "Port response phase"]),
        ("Device loss (W)", "Datasheet switching energy curves", ["Device switching loss"]),
        ("Junction temperature (°C)", "Fine-mesh electrothermal simulation", ["Peak junction temperature"]),
    ]
    rows = []
    for label, reference, keys in objects:
        samples = data.loc[keys]
        rows.append([label, reference] + [" / ".join(fmt(x, 6 if len(keys) > 1 else 4) for x in samples[col])
                    for col in ("MAE", "RMSE", "max_abs", "relative_percent")])
    return ["Quantity", "Reference data or model", "MAE", "RMSE", "Maximum absolute error", "Relative error (%)"], rows

def spectrum():
    data = read("issued_planned_spectrum_bounds").set_index("case", verify_integrity=True)
    rows = []
    for name in ("Balanced", "Localized", "Zero sum", "Nonzero aggregate", "Energy limited", "Band limited"):
        x = data.loc[name]
        if x.absolute_loss_error_W > x.upper_W + 1e-9 or x.feasible_loss_W < x.ideal_floor_W - 1e-9:
            raise ArithmeticError(f"Spectral bound violated in {name}")
        rows.append([name, "<10⁻¹²" if x.max_aggregate_error_kW <= 1e-12 else fmt(x.max_aggregate_error_kW)] +
                    ["<0.001" if abs(v) * 1000 < .001 else fmt(1000 * v) for v in
                     (x.absolute_loss_error_W, x.upper_W, x.ideal_floor_W, x.feasible_loss_W)])
    return ["Case", "Aggregate spectral difference (kW)", "Internal loss difference (mW)", "Theoretical upper bound (mW)",
            "Ideal compensation floor (mW)", "Constrained residual loss (mW)"], rows

def recovery():
    before = read("r3_20_metrics").set_index("state", verify_integrity=True)
    designs = read("r3_20_reserve_designs").set_index("state", verify_integrity=True)
    checks = read("r3_retained_seat_checks")
    paths = read("r3_20_path_replay", dtype={"path": str})
    rows = []
    for state, original in before.iterrows():
        option = designs.loc[state]
        ports = checks[checks.failed_port == original.failed_port]
        if set(ports.slot) != {48, 96, 144, 168, 216, 252} or len(ports) != 6:
            raise ValueError(f"Incomplete retained-seat verification for {state}")
        active = bool(pd.notna(option.needed_capacity) and ports.verified.all()
                      and ports.needed_seats.ge(option.extra_healthy_seats).all())
        x = option if active else original
        sample = paths[(paths.state == state) & (paths.design == active)]
        if len(sample) != 64 or sample.path.nunique() != 64 or sample.by_target.sum() != x.by20:
            raise ValueError(f"Incomplete branch set for {state}")
        complete = sample.end_critical.eq(0) & sample.end_training.eq(0)
        worst = fmt(sample.clearance_min.max(), 0) if complete.all() else ">30"
        margin = " / ".join(f"{int(v):+d}" if v else "0" for v in (original.margin20, x.margin20))
        gains = " / ".join(str(int(v)) for v in (x.capacity_relief, x.energy_relief, x.cooling_relief))
        rows.append([state, f"Port {int(original.failed_port)} outage", margin,
                     f"{int(original.by20)}/64\n{int(x.by20)}/64", f"{fmt(x.p50_min, 0)} / {worst}", gains])
    return ["Initial operating state", "Outage", "20 min margin (initial / controlled)",
            "On-time paths at 20 min (initial / controlled)", "Recovery P50 / worst (min)", "Margin gain (capacity / storage / cooling)"], rows

def partition():
    groups = read("r4_partition_coverage").query("population == 'primary'").groupby("level")
    samples = read("r4_partition_points").query("population == 'primary'")
    cells = read("r4_partition_cells").groupby("level")
    rows = []
    for level, description in (("small", "Small reference system"), ("coarse", "Coarse partition"), ("medium", "Medium partition"),
                               ("high", "Fine partition"), ("full", "Full test system")):
        d = groups.get_group(level)
        pts = samples[samples.level == level]
        admitted, feasible = int(pts.accepted.sum()), int(pts.reference.sum())
        false = int((pts.accepted & ~pts.reference).sum())
        count = len(cells.get_group(level))
        if (count, admitted, feasible, false) != (d.cells.sum(), d.accepted.sum(), d.reference.sum(), d.false_positive.sum()):
            raise ValueError(f"Partition count mismatch for {level}")
        gap = d.gap_kW.mean()
        rows.append([description, str(count), fmt(100 * admitted / feasible, 2), "<0.01" if 0 < gap < .005 else fmt(gap, 2),
                     fmt(100 * false / admitted, 2), fmt(d.offline_s.sum(), 3), fmt(d.online_us.mean(), 2)])
    return ["System or resolution", "Certified cells", "Coverage (%)", "Directional error (kW)",
            "False certification (%)", "Offline time (s)", "Online query time (µs)"], rows

def performance(name, fields):
    d = read(name).set_index("method", verify_integrity=True).loc[list(METHODS)]
    if fields is NORMAL:
        np.testing.assert_allclose(d.metric_1, d.metric_2 + d.delay_USD + d.migration_USD + d.throughput_USD)
        clocks = read("r5_admitted_complete_clocks")
        for method in METHODS:
            c = clocks[(clocks.method == method) & (clocks.schedule == d.at[method, "schedule"])]
            if set(c.repeat) != {0, 1, 2} or len(c) != 3:
                raise ValueError(f"Incomplete R5 clock for {method}")
            np.testing.assert_allclose(1000 * c.complete_optimization_s.quantile(.95), d.at[method, "metric_15"])
    else:
        cases = read("r6_coupled_cases")
        history = read("r6_coupled_missions")
        for method in METHODS:
            a = cases[cases.method == method]
            b = history[history.method == method]
            if len(a) != 18 or a.duplicated(["fault_slot", "failed_port"]).any() or len(b) != 2160:
                raise ValueError(f"Incomplete R6 mission set for {method}")
            healthy = max(b.loc[b.port.ne(i), "util_" + c].abs().max() for i, c in enumerate("ABC", 1))
            reserve = min(b.loc[b.port.ne(i), "energy_" + c].min() for i, c in enumerate("ABC", 1))
            values = [np.where(a.all_restored, a.last_durable_s, 1800).mean(),
                      100 * (1 - a.final_debt_server_s.sum() / a.initial_debt_server_s.sum()),
                      a.final_debt_server_s.mean(), a.rollback_at_fault_server_s.mean(), a.restored_payload_GB.mean(),
                      100 * healthy, b.decay_s.min(), b[["T_P", "T_A", "T_B", "T_C"]].to_numpy().max(),
                      reserve, a.recovery_electricity_USD.mean()]
            np.testing.assert_allclose(values, [d.at[method, f"metric_{i}"] for i in range(1, 11)])
    rows = [[name] + [fmt(v, precision) for v in d[f"metric_{i}"]] for i, (name, precision) in enumerate(fields, 1)]
    return ["Metric", *METHODS], rows

def robustness():
    faults = read("r7_three_refined_registered_faults")
    safety = read("r7_safety_faults").query("cohort == 'registered'")
    records = faults.merge(safety[["method", "sample", "joint_violation"]], on=["method", "sample"], validate="one_to_one")
    rows = []
    for method in METHODS:
        d = records[records.method == method]
        if len(d) != 32 or set(d["sample"]) != set(range(32)):
            raise ValueError(f"Missing a registered perturbation for {method}")
        rows.append([fmt(100 * d.joint_violation.mean(), 1) + "%", fmt(100 * d.restored.mean(), 1),
                     fmt(d.cost_USD.median(), 3), fmt(d.elapsed_ms.quantile(.95), 1)])
    return ["Safety violation rate", "Recovery success rate (%)", "Median cost (USD)", "P95 solution time (ms)"], rows

def export(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tables = [validation(), spectrum(), recovery(), partition(), performance("r5_admitted_normal_metrics", NORMAL),
              performance("r6_coupled_metrics", FAULT), robustness()]
    for index, (headers, rows) in enumerate(tables, 1):
        with (destination / f"R{index}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(headers)
            writer.writerows(rows)
    return destination


if __name__ == "__main__":
    import sys
    print("Seven tables written to", export(sys.argv[1]))
