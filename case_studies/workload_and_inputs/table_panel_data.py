"""Load observations from the published tables on the approved manuscript plotting grids."""
import json

import numpy as np
import pandas as pd

from inputs import OUT
from study_paths import REPOSITORY


def table_sources(table):
    return json.loads((REPOSITORY / "metadata/table_sources.json").read_text("utf8"))[table]


def schedule(table, method):
    ledger = {"R5": "r5_admitted_normal_metrics", "R6": "r6_coupled_metrics"}[table]
    rows = pd.read_csv(OUT / (ledger + ".csv")).set_index("method", verify_integrity=True)
    return str(rows.at[method, "schedule"])


def normal_slots():
    files = [name for name in table_sources("R5") if name.endswith("_slots.csv")]
    measured = pd.concat([pd.read_csv(OUT / name) for name in files], ignore_index=True)
    keys = pd.MultiIndex.from_product((["M1", "M2", "M3", "M4"], range(288)), names=["method", "slot"])
    measured = measured.set_index(["method", "slot"], verify_integrity=True).sort_index()
    if not measured.index.equals(keys):
        raise ValueError("R5 needs one measured record per method and settlement slot")
    for method in keys.levels[0]:
        if set(measured.loc[method, "schedule"]) != {schedule("R5", method)}:
            raise ValueError("The meter and the R5 schedule differ for " + method)
    return measured.reset_index().rename(columns={"issued_kvar": "reactive_kvar"})


def workload_windows():
    """Select the identical measured time series before reading its new prediction."""
    sessions = pd.read_csv(OUT / "r1_workload_test_sessions.csv")
    with np.load(OUT / "telemetry_stage_heldout.npz") as approved, np.load(OUT / "r1_workload_test_pairs.npz") as test:
        result = dict(approved)
        for (hardware, task), rows in sessions.groupby(["hardware", "task"]):
            name = hardware + "_" + task
            observed = approved[name + "_y"]
            matches = []
            for crc in rows.archive_crc32:
                run = test[str(crc)]
                for start in np.flatnonzero(run[:, 1] == observed[0]):
                    window = run[start:start + len(observed)]
                    if np.array_equal(window[:, 1], observed):
                        matches.append(window)
            if len(matches) != 1:
                raise ValueError("Cannot uniquely identify the approved held-out window for " + name)
            window = matches[0]
            np.testing.assert_allclose(window[:, 0] - window[0, 0], approved[name + "_t"], atol=1e-9, rtol=0)
            result[name + "_pred"] = window[:, 2]
    return result


def pressure_classes():
    """Use the published high-resolution R4 decisions at the same 1024 physical points."""
    physical = pd.read_csv(OUT / "issued_pressure_classes.csv").set_index("sample", verify_integrity=True).sort_index()
    points = pd.read_csv(OUT / "r4_partition_points.csv")
    points = points.query("level == 'high' and population == 'primary'").set_index("sample", verify_integrity=True).sort_index()
    reference = pd.read_csv(OUT / "expanded_reference_points.csv").query("depth == 13").set_index("sample").sort_index()
    if len(physical) != 1024 or not physical.index.equals(points.index) or not points.index.equals(reference.index):
        raise ValueError("The pressure cloud and R4 reference samples differ")
    np.testing.assert_allclose(reference[["P_A_kW", "P_B_kW", "Q_kvar"]].values * 1000,
                               points[["A_W", "B_W", "Q_var"]].values, rtol=0, atol=1e-6)
    np.testing.assert_allclose(physical.Q_kvar.values * 1000, points.Q_var.values, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(physical.reference.values, points.reference.values)
    if (points.accepted & ~points.reference).any():
        raise ArithmeticError("R4 admitted a physically rejected observation")
    return physical.assign(certified=points.accepted)
