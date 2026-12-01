"""Recompute the manuscript observations on their original sampling grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inputs import OUT
from table_panel_data import schedule

METHODS = ("M1", "M2", "M3", "M4")


def partition():
    from scipy.integrate import quad
    from r4_partition_coverage import LEVELS, ROOT_LOW, ROOT_HIGH, expanded

    published = pd.read_csv(OUT / "r4_partition_points.csv").query("population=='primary'")
    rows = []

    def measure(depth, model, boxes, gap, seconds, query_us, membership):
        if depth in LEVELS:
            expected = published[published.level == LEVELS[depth]].sort_values("sample")
            np.testing.assert_array_equal(membership, expected.accepted.values)
        # Integrate each disjoint cell along u=P_A+P_B. The width of a rectangle
        # normal to this coordinate is triangular or trapezoidal. Split the integral
        # at every slope change and both clipped ends of the circular Q bound.
        smax=(model.smax-1e-7)/1e6
        p3=model.state.p3/1e6
        qlo,qhi=-ROOT_LOW[2]/1e6,ROOT_HIGH[2]/1e6
        volume=0.
        error=0.
        for box, loss_w in boxes.items():
            a,b,c,d=np.array([box.a,box.b,box.c,box.d])/1e6
            loss=loss_w/1e6
            low,high=a+b,c+d
            changes={a+d,c+b,-p3}
            for radius in (0.,qlo,qhi):
                if radius<=smax:
                    crossing=np.sqrt(smax*smax-radius*radius)-loss
                    if crossing>=0: changes.update((-p3-crossing,-p3+crossing))
            def slice_area(u):
                width=max(0.,min(c,u-b)-max(a,u-d))
                height=np.sqrt(max(0.,smax*smax-(abs(u+p3)+loss)**2))
                return width*(min(qlo,height)+min(qhi,height))
            cell,err=quad(slice_area,low,high,points=sorted(k for k in changes if low<k<high),
                          epsrel=1e-9,epsabs=(c-a)*(d-b)*1e-10)
            volume+=cell
            error+=err
        normalization=np.prod((ROOT_HIGH-ROOT_LOW)/1e6)
        fraction=volume/normalization
        error/=normalization
        rows.append(dict(depth=depth, cells=len(boxes), volume_fraction=fraction,
                         quadrature_error=error, mean_gap_kW=gap,
                         cumulative_seconds=seconds, query_us=query_us))
    expanded(dict(enumerate(range(14))), measure)
    frame = pd.DataFrame(rows)
    if (frame.depth.tolist() != list(range(14)) or (frame.cumulative_seconds.diff().dropna() < 0).any()
            or frame.query_us.min() <= 0 or frame.quadrature_error.max() > 1e-5):
        raise ArithmeticError("Incomplete per-depth R4 measurements or unresolved volume quadrature")
    frame.to_csv(OUT / "r4_panel_depths.csv", index=False)


def per_port_faults():
    from r6_policy_decisions import evaluate
    rows = []
    cases = pd.read_csv(OUT / "r6_coupled_cases.csv")
    for method in METHODS:
        tag = schedule("R6", method)
        evaluate(method, tag, "r6_panel", port_work=rows)
        replay = pd.read_csv(OUT / f"r6_panel_{method}_cases.csv").sort_values(["fault_slot", "failed_port"])
        expected = cases[cases.method == method].sort_values(["fault_slot", "failed_port"])
        for field in ("last_durable_s", "all_restored", "final_debt_server_s", "rollback_at_fault_server_s"):
            np.testing.assert_allclose(replay[field], expected[field], atol=1e-5, rtol=0)
    data = pd.DataFrame(rows, columns=["method", "slot", "failed", "sec", "rate_A", "rate_B", "rate_C"])
    if len(data) != 4*18*120 or data.duplicated(["method", "slot", "failed", "sec"]).any():
        raise ArithmeticError("Incomplete per-port work traces")
    data.to_csv(OUT / "r6_panel_work_attribution.csv", index=False)


def fast_case(method):
    from requalified_normal import fast
    with threadpool_limits(1):
        score = fast(method, schedule("R5", method), percent=25, output_prefix="r5_panel_fast",
                     remeasure=True, use_held_design=True)
        return dict(score, method=method)


def fast_cases():
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(fast_case, METHODS))
    pd.DataFrame(rows).to_csv(OUT / "r5_panel_100kW_s.csv", index=False)


def normal_histories():
    from mission_operating_atlas import seat_mission
    from planned_axis_verification import winding_halfhours
    from thermal_event_history import mission
    tag = schedule("R5", "M4")
    seat_mission(tag, "r5_panel_seat_occupancy.npz")
    with np.load(OUT / f"day_{tag}.npz") as day:
        winding_halfhours(day, "r5_panel_winding_halfhours.csv")
    mission(tuple(schedule("R5", m) for m in ("M1", "M4")), "r5_panel_")


def band_mission():
    from matched_band_mission import resolved_assignment_mission
    resolved_assignment_mission(schedule("R5", "M4"), "r5_panel_")


def daily_physics():
    from mission_domain_trials import daily_transfers
    from modal_mission import daily_spectra
    from case_operating_trials import workpoint_sweep, switch_transient, matched_task_replay
    tags = {m: schedule("R5", m) for m in METHODS}
    daily_transfers(tags, "r5_panel_phase_redistribution.npz")
    daily_spectra(tags["M4"], "r5_panel_mode_distribution.npz")
    for measure in (workpoint_sweep, switch_transient, matched_task_replay):
        measure(tags["M4"], "r5_panel_")


def interaction():
    from matched_band_mission import phase_mission
    phase_mission(schedule("R5", "M4"), "r5_panel_")


def admission():
    from mission_operating_atlas import atlas
    atlas(schedule("R5", "M4"), "r5_panel_admission_atlas.npz")


def recovery_geometry():
    from mission_domain_trials import domain_density
    from service_domain_projection import continuous_recovery_cells, admission_sections
    tags = {m: schedule("R5", m) for m in METHODS}
    coordinates = ["horizon", "heat", "pipeline", "capacity", "energy_units"]
    quantities = ["inverse_max_debt", "forward_max_debt"]
    current = pd.read_csv(OUT / "r3_recomputed_frontier.csv").set_index(coordinates).sort_index()
    original = pd.read_csv(OUT / "backward_forward_frontier.csv").set_index(coordinates).sort_index()
    pd.testing.assert_frame_equal(original[quantities], current[quantities])
    domain_density(tags, "r3_panel_")
    continuous_recovery_cells("r3_panel_", "r3_recomputed_frontier.csv")
    admission_sections(tags["M4"], "r3_panel_")


def compensation():
    from case_storage_envelope import sweep
    from r3_recovery_validation import CASES
    sweep(CASES["M4"], "r2_panel_", certified_command=True)


def fatigue():
    from fast_day import run
    run(schedule("R5", "M4"))


def taylor_and_boxes():
    from case_partition_trials import remainder_trial
    from directional_certification_trials import phases
    from partition_benchmark import stress
    tag=schedule("R5","M4")
    remainder_trial(tag,"r5_panel_")
    phases(tag,"r5_panel_")
    stress(tag,"r5_panel_box_")


def pq_sections():
    import os
    import subprocess
    import sys
    from inputs import ROOT
    from study_paths import module_path
    subprocess.run([sys.executable,str(module_path("issued_pq_sections"))],
                   env=dict(os.environ,SST_TABLE_PANEL_PQ="1"),cwd=ROOT,check=True)


def voltage_windows():
    from issued_approved_voltage import run
    run(schedule("R5", "M4"), "r5_panel_")


if __name__ == "__main__":
    from table_partition_draw_data import run as draw_sections
    jobs = {"taylor": taylor_and_boxes, "pq": pq_sections, "sections": draw_sections,
            "partition": partition, "faults": per_port_faults, "fast": fast_cases,
            "histories": normal_histories, "bands": band_mission, "voltage": voltage_windows, "compensation": compensation, "fatigue": fatigue, "physics": daily_physics,
            "interaction": interaction, "admission": admission, "geometry": recovery_geometry}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", nargs="+", choices=[*jobs,"all"])
    requested=parser.parse_args().measurements
    with threadpool_limits(1):
        for measurement in (list(jobs) if requested==["all"] else requested):
            jobs[measurement]()
            print(measurement, "complete", flush=True)
