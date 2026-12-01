"""Paired causal recovery policies and a separate event-clock check on issued snapshots."""
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from recovery import H, EMAX, HOTMAX, actions, kernel, replay, snapshot
from recovery_geometry import ForwardOracle
from rack_transfer import prefault_resources
from requalified_normal import CASES

MINUTES_PER_STEP = 5
EVENT_SECONDS_TOL = 1.0
WORK_TOL_SERVER_S = 1e-6
SLOTS = (48, 96, 144, 168, 216, 252)


def earliest_clearance_policy(capacity):
    """Minimize failures, terminal work and then summed censored clearance on the full binary tree."""
    @lru_cache(None)
    def choices(energy, heat, pipe):
        return tuple(actions(energy, heat, pipe, capacity, 0))

    @lru_cache(None)
    def solve(k, energy, heat, pipe, debt, last_owed):
        if k == H:
            return (int(debt > 0), debt, min(H, last_owed + 1), 0), None
        best, action = None, None
        for burst, launch, service, next_energy, next_heat, next_pipe in choices(energy, heat, pipe):
            totals = [0, 0, 0, (burst + launch) * 2**(H - k)]
            for shock in (0, 1):
                owed = max(0, debt + 2 + shock - max(0, service - shock))
                cost, _ = solve(k+1, next_energy, min(HOTMAX, next_heat+shock), next_pipe,
                                owed, k+1 if owed else last_owed)
                for i, value in enumerate(cost):
                    totals[i] += value
            score = tuple(totals)
            if best is None or score < best:
                best, action = score, (burst, launch)
        return best, action

    def control(k, energy, heat, pipe, debt, history):
        # Only states observed up to this decision enter the policy.
        last = max((i for i, step in enumerate(history) if step[0] > 0), default=-1)
        return solve(k, energy, heat, pipe, debt, last)[1]
    return control


def clearance(trajectory):
    positive = np.flatnonzero(trajectory[:, 0] > 0)
    if trajectory[-1, 0]:
        return np.nan
    return MINUTES_PER_STEP * (1 + int(positive[-1])) if len(positive) else 0.


def path_trials():
    states = pd.read_csv(OUT/"explicit_recovery_witnesses.csv")
    paths, summaries = [], []
    branches = list(product((0, 1), repeat=H))
    for w in states.itertuples():
        cap, e, heat, debt = int(w.capacity), round(w.energy_kWh / 1.5), int(w.heat_class), int(w.debt)
        inverse = kernel(cap, H)
        oracle = ForwardOracle(cap)
        promised = debt <= inverse[0, e, heat, 0]
        deadline_frontier = [oracle.boundary(e, heat, 0, h) for h in range(1, H+1)]
        if promised != oracle.feasible(e, heat, 0, debt, H) or promised != w.inverse:
            raise ArithmeticError("Different recovery verdicts at the same initial state")
        controller = earliest_clearance_policy(cap)
        paired = []
        for shocks in branches:
            old = replay(cap, e, heat, debt, shocks, inverse)
            new = replay(cap, e, heat, debt, shocks, inverse, controller=controller)
            paired.append(dict(state=w.state, failed_port=w.failed_port, path="".join(map(str, shocks)),
                               former_end_debt=int(old[-1, 0]), end_debt=int(new[-1, 0]),
                               former_clearance_min=clearance(old), clearance_min=clearance(new)))
        paths.extend(paired)
        z = pd.DataFrame(paired)
        old_times = z.former_clearance_min.fillna(30.)
        times = z.clearance_min.fillna(30.)
        half = len(branches)//2-1
        p50 = np.sort(z.clearance_min.fillna(np.inf))[half]
        previous_p50 = np.sort(z.former_clearance_min.fillna(np.inf))[half]
        relief = (ForwardOracle(cap+1).boundary(e,heat,0,H), oracle.boundary(min(e+1,EMAX),heat,0,H),
                  oracle.boundary(e,max(heat-1,0),0,H))
        summaries.append(dict(state=w.state, failed_port=w.failed_port, inverse=bool(promised),
                              forward=bool(w.forward), paths=len(paired), successes=int(z.end_debt.eq(0).sum()),
                              former_successes=int(z.former_end_debt.eq(0).sum()), firm_debt_30=deadline_frontier[-1],
                              firm_debt_25=deadline_frontier[-2], initial_debt=debt,
                              needed_debt_reduction_for_25=max(0, debt-deadline_frontier[-2]) if deadline_frontier[-2]>=0 else np.nan,
                              former_observed_mean_min=old_times.mean(), observed_mean_min=times.mean(),
                              former_p50_min=previous_p50, p50_min=p50,
                              capacity_relief=relief[0]-deadline_frontier[-1], energy_relief=relief[1]-deadline_frontier[-1],
                              cooling_relief=relief[2]-deadline_frontier[-1],
                              former_worst_observed_min=old_times.max(), worst_observed_min=times.max(),
                              paths_earlier=int((times<old_times).sum()), paths_later=int((times>old_times).sum()),
                              firm_minutes=next((5*(i+1) for i, limit in enumerate(deadline_frontier) if debt<=limit),np.nan)))
        oracle.feasible.cache_clear()
    frame = pd.DataFrame(paths)
    previous = pd.read_csv(OUT/"explicit_forward_paths.csv",dtype={"shock_path":str}).rename(
        columns={"shock_path":"path","final_debt":"reference_debt","clearance_min":"reference_time"})
    matched = frame.merge(previous,on=["state","failed_port","path"],validate="one_to_one",how="outer",indicator=True)
    if (not matched._merge.eq("both").all() or not matched.former_end_debt.eq(matched.reference_debt).all()
            or not np.allclose(matched.former_clearance_min,matched.reference_time,equal_nan=True)):
        raise ArithmeticError("Former witness trajectories were not reproduced")
    frame.to_csv(OUT/"r3_paired_paths.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT/"r3_witness_metrics.csv", index=False)


def event_trials(replay_events=True):
    from external_thermal_and_service import service
    tag = CASES["M4"]
    if replay_events:
        service(tag, budget=9, evidence_stem="r3")
    ledger = pd.read_csv(OUT/"r3_independent_completion.csv")
    jobs = pd.read_csv(OUT/"r3_job_acknowledgements.csv")
    schedule = np.load(OUT/f"day_{tag}.npz")
    inference = np.load(OUT/"day_input.npz")["inference"]
    cases = pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4' and budget==9").rename(columns={"fault_slot":"slot"})
    combined = ledger.merge(cases,on=["slot","failed_port"],how="outer",validate="one_to_one",indicator=True)
    if not combined._merge.eq("both").all() or set(zip(combined.slot, combined.failed_port)) != set(product(SLOTS, (1,2,3))):
        raise ArithmeticError("Mismatched issued event or missing completion ledger")
    rows = []
    for w in combined.itertuples():
        p, t = w.failed_port-1, w.slot
        energy, temperature = prefault_resources(schedule, t)
        cap,e,hot,q = snapshot(p, schedule["seats"][t], energy, temperature[1:], schedule["pending"][t,p], inference[t])
        limit = int(kernel(cap,H)[0,e,hot,0])
        records = jobs[(jobs.slot==t) & (jobs.failed_port==p+1)]
        work = (records.target_server_s - records.acked_server_s).clip(lower=0).sum()
        realized = bool(work <= WORK_TOL_SERVER_S and w.interrupted_service_server_s <= WORK_TOL_SERVER_S)
        if (len(records)!=w.tasks or records.job.duplicated().any() or abs(work-w.ledger_debt_server_s)>WORK_TOL_SERVER_S
                or (realized and not records.target_met_s.notna().all())):
            raise ArithmeticError("Missing task or mismatched outstanding work")
        ack = float(records.target_met_s.max()) if realized and len(records) else (0. if realized else np.nan)
        rows.append(dict(slot=t, failed_port=p+1, schedule=tag, capacity=cap, energy_units=e, heat=hot,
                         ingress_debt=q, certified=q<=limit, max_certified_debt=limit, actual_complete=realized,
                         false_safe=q<=limit and not realized, event_s=ack, reported_s=w.service_model_completion_s,
                         clock_error_s=abs(ack-w.service_model_completion_s) if realized else np.nan,
                         margin_to_deadline_s=1800-ack if realized else np.nan, ledger_remaining_server_s=work,
                         interrupted_server_s=w.interrupted_service_server_s, active_standby_racks=w.budget))
    events = pd.DataFrame(rows)
    events.to_csv(OUT/"r3_physical_events.csv",index=False)
    return events


def resource_trials():
    from checkpoints import normal
    from external_thermal_and_service import durable_evidence
    from rack_transfer import rack_loads, decide_fault
    from task_recovery import PortRecovery
    tag = CASES["M4"]
    foundation, history = rack_loads(tag), normal(tag, save=False)
    issued = pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4'")
    keys = ["fault_slot","failed_port","budget"]
    if set(issued[keys].itertuples(index=False,name=None)) != set(product(SLOTS,(1,2,3),range(13))) or issued.duplicated(keys).any():
        raise ValueError("The resource sweep must cover every issued outage and every budget")
    projections = pd.read_csv(OUT/"r3_physical_events.csv").set_index(["slot","failed_port"])
    rows = []
    for w in issued.itertuples():
        start, failed = w.fault_slot, w.failed_port-1
        mask = tuple(getattr(w, "mask_"+c) for c in "ABC")
        _,route,wires,_,_ = decide_fault("M4",start,failed,foundation,override=mask)
        sim = PortRecovery(tag,failed,start,H,history,wiring=(route,wires,foundation[0]))
        projected = bool(projections.loc[(start,failed+1),"certified"])
        # A sufficient candidate for keeping the issued service trajectory: all racks
        # needed by affected training jobs ride through, with room for critical inference
        # at the start of every slot. Reboots between these observations only add seats.
        needed = {s//6 for job in sim.tasks for s in sim.seating[job]}
        live = {r for r,wiring in enumerate(wires) if wiring and wiring.eligible and wiring.retained}
        inference_fits = all(sim.available(t*300.,commit=False)[1]==0 for t in range(start,start+H))
        screened = projected and needed.issubset(live) and inference_fits
        outcome, _ = sim.run()
        acks, _, work, last = durable_evidence(sim)
        restored = work<=WORK_TOL_SERVER_S and outcome["interrupted_service_server_s"]<=WORK_TOL_SERVER_S
        if (restored!=bool(w.all_restored) or len(acks)!=w.affected_jobs
                or abs(work-w.final_debt_server_s)>WORK_TOL_SERVER_S or
                (restored and abs(last-w.last_durable_s)>EVENT_SECONDS_TOL)):
            raise ArithmeticError(f"Independent resource replay disagrees for {(start,failed+1,w.budget)}")
        rows.append(dict(slot=start,failed_port=failed+1,active_racks=w.budget,mask_A=mask[0],mask_B=mask[1],mask_C=mask[2],
                         projected=projected, required_racks=len(needed), required_retained=len(needed & live),
                         inference_fits=inference_fits, screened=screened, restored=restored, debt_server_s=work,
                         completion_s=last if restored else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"r3_resource_sweep.csv",index=False)


def witness_coverage():
    states = pd.read_csv(OUT/"explicit_recovery_witnesses.csv")
    archived = pd.read_csv(OUT/"issued_daily_recovery_samples.csv").query("method=='M4' and heat_shift_K==0")
    if len(archived)!=864 or archived.duplicated(["slot","port"]).any():
        raise ValueError("Incomplete issued-day pre-fault state grid")
    rows = []
    for w in states.itertuples():
        exact = archived[(archived.port==w.failed_port)&(archived.capacity==w.capacity)&
                         (archived.energy_units*1.5==w.energy_kWh)&(archived.heat==w.heat_class)&
                         (archived.required_debt==w.debt)]
        rows.append(dict(state=w.state, archive_states=len(archived), same_initial_state=len(exact),
                         in_event_replay=int(exact.slot.isin(SLOTS).sum())))
    pd.DataFrame(rows).to_csv(OUT/"r3_witness_coverage.csv",index=False)


def verify_frontiers():
    old = pd.read_csv(OUT/"backward_forward_frontier.csv")
    keys = ["horizon","heat","pipeline","capacity","energy_units"]
    expected = set(product((1,2,3,6), range(HOTMAX+1), (0,1), range(11), range(EMAX+1)))
    if old.duplicated(keys).any() or set(old[keys].itertuples(index=False,name=None)) != expected:
        raise ValueError("Incomplete or duplicated finite recovery states")
    oracles = {c:ForwardOracle(c) for c in range(11)}
    values = []
    for h,t,p,c,e in old[keys].itertuples(index=False,name=None):
        backward = max(-1,int(kernel(c,h)[0,e,t,p]))
        forward = oracles[c].boundary(e,t,p,h)
        values.append((backward,forward))
    current = old[keys].copy()
    current[["inverse_max_debt","forward_max_debt"]] = values
    current.to_csv(OUT/"r3_recomputed_frontier.csv", index=False)
    ForwardOracle.feasible.cache_clear()


if __name__=="__main__":
    with threadpool_limits(1):
        verify_frontiers()
        path_trials()
        event_trials()
        resource_trials()
        witness_coverage()
