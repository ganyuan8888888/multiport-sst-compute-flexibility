"""Paired R7 safety replays against case limits, pre-fault recoverability and source voltage."""
from study_paths import CONFIG
import argparse
import json
from functools import lru_cache, partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from case_recovery_sections import OpenPortDynamics
from electrical import L, VDC
from historical_daily_optimization import grid_control, task_state
from inputs import OUT
from mission_operating_atlas import background_records, complex_radial
from r5_batch_bridge import intervals, phase_solution
from r7_online_models import radial
from r7_paired_days import DATE_TAG, DEST, METHODS, DatedExperiment, feeder, project
from r7_paired_faults import CURRENT_A, JUNCTION_C
from recovery import H, kernel, snapshot
from recovery_geometry import ForwardOracle
from region_certificate import SliceState, ThermalMemory
from sampled_ports import state_matrices
from thermal import TAU
from voltage_limit_study import minimum_task_power, relaxed_voltage_ceiling

DAY_KEYS = ["group", "date", "method"]
GROSS = ["gross_" + port + "_kW" for port in "ABC"]
BANK = ["bank_" + port + "_kW" for port in "ABC"]
COHORTS = ("registered", "independent", "holdout")


def write_table(frame, name):
    output = OUT / ("r7_safety_" + name + ".csv")
    temp = output.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(output)


@lru_cache(maxsize=None)
def state_verdict(capacity, energy, hot, debt):
    boundary = int(kernel(capacity)[0, energy, hot, 0])
    forward = oracle(capacity).feasible(energy, hot, 0, debt, H)
    if (boundary >= debt) != forward:
        raise ArithmeticError(("forward/backward disagreement", capacity, energy, hot, debt))
    return boundary, bool(forward)


@lru_cache(maxsize=None)
def oracle(capacity):
    return ForwardOracle(capacity)


def internal_day(day, bank, energy, temperature, arrivals):
    net = day["load"] - bank
    phase = phase_solution(net)
    rms = intervals(phase)[-1]
    alpha = np.array([-np.linalg.eigvals(state_matrices(1000*g, 1000*b, ph[1:],
                              np.full(3, VDC))[0]).real.max()
                       for g, b, ph in zip(day["load"], bank, phase)])
    if temperature.shape != (288, 4, 4) or not np.isfinite(np.c_[net, phase, rms, alpha, energy,
                                                   temperature.reshape(288, -1)]).all():
        raise ArithmeticError("Missing daily operating points")
    internal = ((abs(net).max(axis=1) > SliceState.terminal_kw_limit) |
                (abs(phase).max(axis=1) > SliceState.phase_limit) |
                (rms > SliceState.current_limit).any(axis=1) |
                (temperature.max(axis=(1, 2)) > SliceState.temperature_limit) |
                (alpha < SliceState.minimum_decay))
    direct = np.vstack((np.full(3, 100.), energy[:-1]))
    chip = np.vstack((np.full(3, 38.), temperature[:-1, 1:, :].max(axis=2)))
    first = None
    failures = 0
    minimum = float("inf")
    for slot in range(len(bank)):
        for port in range(3):
            cap, e, hot, debt = snapshot(port, day["seats"][slot], direct[slot], chip[slot],
                                         day["pending"][slot, port], arrivals[slot])
            boundary, ok = state_verdict(cap, e, hot, debt)
            minimum = min(minimum, boundary-debt)
            if not ok:
                failures += 1
                if first is None:
                    first = (slot, port+1, cap, e, hot, debt, max(-1, boundary))
    keys = ("first_slot", "first_failed_port", "first_cap", "first_energy", "first_heat",
            "first_debt", "first_safe_debt_boundary")
    return dict(internal_bad_slots=int(internal.sum()), peak_port_kW=float(abs(net).max()),
                peak_phase_rad=float(abs(phase).max()), winding_utilization=float((rms / SliceState.current_limit).max()),
                peak_winding_A=float(rms.max()), peak_junction_C=float(temperature.max()), min_decay_s=float(alpha.min()),
                min_predecessor=int(minimum), contingency_states=len(bank)*3, outside_states=failures,
                **dict(zip(keys, first or (None,)*len(keys))))


def daily():
    reference = pd.read_csv(OUT/"r7_paired_days.csv").set_index(DAY_KEYS, verify_integrity=True)
    exp = DatedExperiment(compiled=True)
    fixed = {m:exp.fixed(m) for m in METHODS}
    arrivals = exp.inputs[1]["inference"]
    fixed_safety = {m:internal_day(data[6], data[4], data[5], data[7], arrivals) for m, data in fixed.items()}
    pmin = minimum_task_power(*exp.inputs) - 300.  # all three 100-kW banks, even if empty
    levels = json.loads((CONFIG / "revision_comparison_protocol.json").read_text("utf8"))["combined_pressure"]["levels"]
    levels = [float(level["feeder_pu"]) for level in levels]
    rows = []
    pressure = []
    for date, bp, bq in background_records():
        ceilings = {}
        for m in METHODS:
            p0, request, node, _, _, _, _, _, _ = fixed[m]
            with np.load(DEST/(date+"_"+m)/"decision.npz") as saved:
                day, _ = task_state(saved["plan"], exp.inputs)
                full = internal_day(day, saved["battery"], saved["energy"], saved["junction_C"], arrivals)
                for group, internal in [("settled", fixed_safety[m]), ("reoptimized", full)]:
                    key = (group, date, m)
                    original = reference.loc[key]
                    p = p0 if group == "settled" else saved["site_kW"]
                    labels = dict(group=group, date=date, method=m)
                    for supply in levels:
                        solver = partial(radial, source_pu=supply)
                        if group == "settled":
                            q, v, amps = project(p, request, bp, bq, node, solver)
                        else:
                            q, v, amps = grid_control(p, bp, bq, node, solver)
                        # Cross-check the entire AC field with a second sweep, including the worst bus.
                        v2, a2, _ = complex_radial(bq, bp, p, q, node, source_pu=supply)
                        np.testing.assert_allclose(v, v2, atol=2e-9, rtol=0)
                        np.testing.assert_allclose(amps, a2, atol=2e-6, rtol=0)
                        if np.max(np.hypot(p, q) - 1250.*v[:, node-1]) > 1e-6:
                            raise ArithmeticError(("AFE limit", key, supply))
                        field = feeder(v, amps)
                        if (supply,node) not in ceilings:
                            ceilings[supply,node] = relaxed_voltage_ceiling(bp, pmin, reactive_bg=bq,
                                                                           source_pu=supply, node=node)
                        upper = ceilings[supply,node]
                        # The upper bound is conditional on a safe network, not a surrogate voltage.
                        forced = (upper[:, 1:] < .95-1e-8).any(axis=1)
                        if np.any(forced & ~(((v[:,1:]<.95)|(v[:,1:]>1.05)).any(axis=1)|(amps>300.).any(axis=1))):
                            raise ArithmeticError(("Incompatible voltage ceiling", key, supply))
                        pressure.append(dict(**labels, source_pu=supply, **field,
                            unavoidable_slots=int(forced.sum()), weakest_voltage_ceiling_pu=float(upper[:,1:].min())))
                        if supply == 1.04:
                            for col in ("v_min","v_max","branch_max_A"):
                                np.testing.assert_allclose(field[col], original[col], atol=3e-6, rtol=0)
                            if group == "reoptimized":
                                np.testing.assert_allclose(saved["reactive_kvar"], q, atol=3e-6, rtol=0)
                                np.testing.assert_allclose(saved["voltage"], v, atol=3e-8, rtol=0)
                            for col in ("peak_winding_A","peak_junction_C","min_decay_s","min_predecessor","max_port_kW"):
                                value=internal["peak_port_kW" if col=="max_port_kW" else col]
                                np.testing.assert_allclose(value, original[col], atol=2e-7, rtol=0)
                            bad = bool(field["safety_violation"] or internal["internal_bad_slots"])
                            reserve = bool(internal["outside_states"])
                            rows.append(dict(**labels, **field, **internal, electrical_violation=bad,
                                             discrete_predecessor_violation=reserve))
        print("Replayed", date, flush=True)
    official = pd.DataFrame(rows)
    grid = pd.DataFrame(pressure)
    if (len(official)!=240 or official.duplicated(DAY_KEYS).any() or
        len(grid)!=720 or grid.duplicated(DAY_KEYS+["source_pu"]).any()):
        raise ArithmeticError("Incomplete R7 paired date or source population")
    write_table(official,"days")
    write_table(grid,"source_levels")
    print(official.groupby(["group","method"])[["electrical_violation","discrete_predecessor_violation"]].sum())


def physical_fault(sample, segments):
    port = int(sample.failed_port)-1
    leak = np.array([sample.leak_P, sample.leak_A, sample.leak_B, sample.leak_C])
    magnetic = np.full((4,4),L[0,1]) + np.diag(leak*(L.diagonal()-L[0,1]))
    dyn = OpenPortDynamics(port, ThermalMemory(np.zeros((4,len(TAU))),0.),inductance=magnetic)
    extremes = []
    unique = segments.drop_duplicates(GROSS+BANK)
    for row in unique.itertuples(index=False):
        gross = np.array([getattr(row,c) for c in GROSS])
        bank = np.array([getattr(row,c) for c in BANK])
        point = dyn.link.solve((gross-bank)*1000.)
        peak = point.rms_a.max()
        if abs(peak-row.winding_A)>2e-7:
            raise ArithmeticError(("event current mismatch", sample.method, sample.sample))
        decay = dyn.linearization(gross,bank,point)
        extremes.append((point.phase_margin_rad,point.current_margin_a,decay,abs(gross-bank).max(),peak))
    margins=np.asarray(extremes)
    if (not len(margins) or not np.isfinite(margins).all() or
        not np.isclose(margins[:,4].max(),sample.post_winding_A,atol=2e-7) or
        not np.isclose(max(segments.start_C.max(),segments.end_C.max()),sample.post_junction_C,atol=2e-7)):
        raise ArithmeticError("Incomplete post-isolation operating points")
    original=bool(sample.peak_winding_A>CURRENT_A or sample.peak_junction_C>JUNCTION_C)
    electrical=bool(original or (margins[:,:2]<0).any() or margins[:,2].min()<SliceState.minimum_decay or
                    margins[:,3].max()>SliceState.terminal_kw_limit)
    missed=bool(max(sample.debt_server_s,sample.shortfall_server_s,sample.healthy_shortfall_server_s)>1e-6)
    if original!=sample.safety_violation or missed==sample.restored:
        raise ArithmeticError("Inconsistent original fault boundary")
    return dict(method=sample.method,sample=sample.sample,slot=sample.slot,failed_port=sample.failed_port,
                peak_winding_A=sample.peak_winding_A,peak_junction_C=sample.peak_junction_C,
                post_angle_margin_rad=margins[:,0].min(),post_current_margin_A=margins[:,1].min(),
                post_min_decay_s=margins[:,2].min(),post_max_port_kW=margins[:,3].max(),
                unique_points=len(unique),original_violation=original,electrical_violation=electrical,
                recovery_constraint_violation=missed,joint_violation=electrical or missed)


def faults():
    result=[]
    for cohort in COHORTS:
        prefix="r7_three_refined_"+cohort
        scenarios=pd.read_csv(OUT/(prefix+"_faults.csv"))
        events=pd.read_csv(OUT/(prefix+"_events.csv")).groupby(["method","sample"])
        for sample in scenarios.itertuples(index=False):
            segments=events.get_group((sample.method,sample.sample)).sort_values("begin_s")
            if segments.begin_s.iloc[0]!=0. or abs(segments.end_s.iloc[-1]-1800.)>1e-7:
                raise ArithmeticError("Truncated electrical replay")
            result.append(dict(cohort=cohort,**physical_fault(sample,segments)))
        print("Replayed",cohort,flush=True)
    frame=pd.DataFrame(result)
    if len(frame)!=384 or frame.duplicated(["cohort","method","sample"]).any():
        raise ArithmeticError("Incomplete R7 fault cohorts")
    write_table(frame,"faults")
    print(frame.groupby(["cohort","method"])[["electrical_violation","joint_violation"]].sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope",choices=("days","faults","all"),nargs="?",default="all")
    with threadpool_limits(1):
        scope=parser.parse_args().scope
        if scope in ("days","all"):daily()
        if scope in ("faults","all"):faults()
