"""Run the simulation platform, numerical case studies and research-data checks."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from study_paths import DATA, OUTPUT, REPOSITORY, SOURCE_DIRS, module_path

# Imported scientific modules retain their published names across nested worker processes.
search = [REPOSITORY, REPOSITORY / "tools", *SOURCE_DIRS]
sys.path[:0] = [str(p) for p in search]
os.environ["PYTHONPATH"] = os.pathsep.join([*map(str, search), *filter(None, [os.environ.get("PYTHONPATH")])])
from resources import install_archive, inventory, upstream, verify_reference

SCOPES = {
    "inputs": [("inputs",)],
    "r1": [(n,) for n in ("r1_workload_calibration", "r1_workload_transfer", "r1_workload_range_map", "r1_carrier_voltage", "r1_validation_scores")],
    "r2-r3": [("r23_trials",)],
    "r4": [("r4_partition_coverage",), ("r4_partition_checks",)],
    "r5": [("r5_active_pool_trials", "--policies", "one_active"),
           ("r5_causal_bank_control", "--variants", "regulated_witness_local_efficient"),
           ("r5_request_validation", "--m4", "M4VoltageExchange"),
           ("r5_batch_bridge", "M4VoltageExchange", "--output", "r5_admitted_bridge.csv"),
           ("r5_request_clock", "regulated_witness_local_efficient", "--prefix", "r5_admitted"),
           ("r5_feedback_clock", "--m4", "M4VoltageExchange", "--prefix", "r5_admitted"),
           ("normal_meter",)],
    "r6": [("r6_request_replay", "--native", "--m4", "M4RoutedRegulatedGrid", "--prefix", "r6_coupled"),
           ("r6_request_replay", "--native", "--m4", "M4RoutedRegulatedGrid", "--prefix", "r6_coupled", "--matched-only")],
    "r7": [(n, *args) for n, args in (
        ("r7_paired_days", []), ("r7_paired_faults", []), ("r7_reserve_sensitivity", []),
        ("r7_reserve_sensitivity", ["--preventive"]), ("r7_three_rack_design", []), ("r7_three_rack_validation", []),
        ("r7_checkpoint_shares", []), ("r7_checkpoint_refresh", []), ("r7_three_task_causes", []),
        ("r7_three_rack_validation", ["--refined"]), ("r7_safety_replay", []), ("r7_voltage_response", []),
        ("r7_safety_storage", []), ("r7_dated_contingencies", []))],
    "feeder": [("multiphase_powerflow",)],
    "panel-observations": [("table_panel_runs", "all")],
}

def configure():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(OUTPUT / "cache/numba"))
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONUTF8"] = "1"

def working_copy():
    work = OUTPUT / "run"
    target = work / "results"
    target.mkdir(parents=True, exist_ok=True)
    # A fresh run starts from the published intermediate states. Preserve an existing run.
    for item in (REPOSITORY / "results").rglob("*"):
        if item.is_file():
            dest = target / item.relative_to(REPOSITORY / "results")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, dest)
    return work

def run_script(step, work):
    name, *args = step
    print("Running", name, *args, flush=True)
    subprocess.run([sys.executable, "-B", str(module_path(name)), *args], check=True, cwd=work,
                   env={**os.environ, "SST_RUN_ROOT": str(work), "SST_DATA_DIR": str(DATA)})

def matlab_replay(work, mode):
    engine = shutil.which("matlab")
    if engine is None:
        raise RuntimeError("MATLAB, Simulink and Simscape are required for this command.")
    plant = work / "simscape"
    shutil.copytree(REPOSITORY / "simulation_platform/simscape", plant, dirs_exist_ok=True)
    # The model builders resolve the sibling results directory from their own location.
    quote = lambda p: str(p).replace("'", "''")
    setup = f"cd('{quote(plant)}');addpath(pwd);"
    if mode == "check":
        command = ("load_system('casebridge_lib');load_system('SST_FourPort_Switched');"
                   "load_system('SST_AI_ClosedLoop');disp('Loaded both plants and the component library.');")
    elif mode == "switched":
        command = "build_switch_model;"
    else:
        command = "build_switch_model;build_closed_replay;run_dense_bench;replay_metered_carrier;"
    subprocess.run([engine, "-batch", setup + command], cwd=work, check=True)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Check the numerical records, observation inputs and seven result tables.")
    sub.add_parser("tables", help="Generate seven tables in build/tables from the publication records.")
    sub.add_parser("bench", help="Evaluate the analytical winding model against the four-port prototype.")
    g = sub.add_parser("fetch", help="Install checksum-pinned upstream inputs from the source or an offline mirror.")
    g.add_argument("group", choices=("profiles", "all"))
    g.add_argument("--archive", type=Path, help="Path to upstream-inputs.zip for offline installation.")
    a = sub.add_parser("prepare", help="Initialize a separate working copy for computational studies.")
    a.add_argument("--supplement", type=Path, help="Install supplementary-calculation-records.zip into the run.")
    e = sub.add_parser("experiment", help="Execute a study on the working copy of the data.")
    e.add_argument("study", choices=SCOPES)
    r = sub.add_parser("module", help="Run one scientific module by filename stem.")
    r.add_argument("name", help="See metadata/source_files.csv for the source catalogue.")
    r.add_argument("arguments", nargs=argparse.REMAINDER)
    t = sub.add_parser("run-tables", help="Tabulate the current experiment workspace in build/run-tables.")
    m = sub.add_parser("simscape", help="Load or execute the MATLAB reference plants in the run directory.")
    m.add_argument("mode", choices=("check", "switched", "all"))
    sub.add_parser("stats", help="Recount authored source lines and model assets.")
    args = cli.parse_args()
    configure()
    if args.command == "fetch":
        upstream(args.group, args.archive)
    elif args.command == "prepare":
        work = working_copy()
        if args.supplement:
            install_archive(args.supplement, inventory("supplementary_records.csv"), work / "results")
        print("Experiment workspace:", work)
    elif args.command == "stats":
        from code_statistics import generate
        generate()
    elif args.command in ("experiment", "module", "simscape", "run-tables"):
        work = working_copy()
        if args.command == "simscape":
            matlab_replay(work, args.mode)
        elif args.command == "module":
            run_script((args.name, *args.arguments), work)
        elif args.command == "run-tables":
            run_script(("manuscript_tables", str(OUTPUT / "run-tables")), work)
        else:
            for step in SCOPES[args.study]:
                run_script(step, work)
    elif args.command == "bench":
        import numpy as np
        from electrical import bench
        measured, predicted, *_ = bench()
        error = predicted - measured
        print(f"{error.size} port measurements; MAE {np.abs(error).mean():.4f} W; "
              f"RMSE {np.sqrt(np.mean(error**2)):.4f} W; relative error "
              f"{100 * np.linalg.norm(error) / np.linalg.norm(measured):.4f}%.")
    else:
        from manuscript_tables import export
        if args.command == "tables":
            print("Seven tables written to", export(OUTPUT / "tables"))
        else:
            records, observations, tables = verify_reference()
            with tempfile.TemporaryDirectory(dir=OUTPUT) as temp:
                export(temp)
                for key in range(1, 8):
                    name = f"R{key}.csv"
                    if not filecmp.cmp(str(Path(temp) / name), str(REPOSITORY / "publication/tables" / name), shallow=False):
                        raise ValueError(f"Recomputed table differs: {name}")
            print(f"Verified {records} numerical records, {observations} observation manifests and {tables} regenerated tables.")

if __name__ == "__main__":
    main()

