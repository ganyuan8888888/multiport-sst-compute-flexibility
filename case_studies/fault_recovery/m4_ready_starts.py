"""Test earlier starts for already promised checkpoints on the same rack and network resources."""
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import normal
from dispatch import base
from fabric import DirectedTopology
from historical_daily_optimization import task_state
from inputs import OUT
from m4_checkpoint_policy import last_writes
from m4_checkpoint_service import lower_bound
from m4_firm_policy import TAG, firm_banks, issue_action
from m4_dispatch_refinement import POLICY, SOURCE
from requalified_normal import actual_power, standing_power
from preventive_voltage_response import derive_floors
from m4_prefault_starts import claims
from standby_gang_predecessor import SLOTS


def required_writes(history, fabric):
    result = {}
    for slot in SLOTS:
        for port in range(3):
            writes = last_writes(history, slot, port)
            result[slot, port] = (claims(history[2], slot * 300., port),
                                  lower_bound(writes, fabric, slot), writes)
    return result


def service_difference(reference, trial):
    target_loss = window_loss = 0.
    for key, (prior, _, _) in reference.items():
        current = trial[key][0]
        for job, (absolute, owed) in prior.items():
            due, work = current.get(job, (0., 0.))
            target_loss += max(0., absolute - due)
            window_loss += max(0., owed - work)
    return target_loss, window_loss


def candidate_starts(jobs, events):
    trials = {}
    for (slot, port), (_, _, writes) in events.items():
        if not writes:
            continue
        last = max(w.ready for w in writes)
        critical = []
        for write in writes:
            job = jobs[write.job]
            if job.start_slot == job.release:
                continue
            options = [(job.index, start) for start in range(job.release, job.start_slot)]
            for move in options:
                trials[(move,)] = (slot, port)
            if write.ready == last:
                critical.append(options + [(job.index, job.start_slot)])
        # A pair of checkpoints with the same latest release may have to move together.
        for moves in product(*critical):
            changed = tuple(sorted((j, s) for j, s in moves if s < jobs[j].start_slot))
            if changed:
                trials[changed] = (slot, port)
    return trials


def evaluate(moves, jobs, reference, fabric):
    trial_jobs = list(jobs)
    for index, slot in moves:
        trial_jobs[index] = replace(jobs[index], start_slot=slot)
    try:
        history = normal(TAG, save=False, topology=fabric, scheduled_jobs=trial_jobs)
    except (ArithmeticError, RuntimeError) as error:
        if "capacity" not in str(error) and "reservations exceed" not in str(error):
            raise
        return dict(status="seat_capacity")
    events = required_writes(history, fabric)
    loss, work = service_difference(reference, events)
    return dict(status="retained" if max(loss, work) < 1e-7 else "obligation_changed",
                target_shortfall_server_s=loss, window_shortfall_server_s=work,
                mean_floor_s=float(np.mean([x[1] for x in events.values()])),
                events=events)


def run():
    fabric = DirectedTopology.cluster()
    history = normal(TAG, save=False, topology=fabric)
    jobs = history[0]
    reference = required_writes(history, fabric)
    base_floor = np.mean([x[1] for x in reference.values()])
    trials = candidate_starts(jobs, reference)
    rows = []
    winners = {}
    for moves, (slot, port) in sorted(trials.items()):
        result = evaluate(moves, jobs, reference, fabric)
        events = result.pop("events", None)
        score = float("inf")
        if events is not None:
            score = events[slot, port][1]
            result["event_floor_s"] = score
            result["previous_event_floor_s"] = reference[slot, port][1]
        rows.append(dict(slot=slot, port=port+1, moves=str(moves), **result))
        if result["status"] == "retained" and result["mean_floor_s"] < base_floor-1e-6:
            key = (slot, port)
            candidate = (result["mean_floor_s"], len(moves), moves)
            if key not in winners or candidate < winners[key]:
                winners[key] = candidate
    combined = tuple(sorted(set(item for _, _, moves in winners.values() for item in moves)))
    if not combined:
        combined_result = dict(status="no_faster_legal_start", mean_floor_s=base_floor)
    else:
        if len({j for j, _ in combined}) != len(combined):
            raise ArithmeticError("A job received different starts in two scenarios")
        combined_result = evaluate(combined, jobs, reference, fabric)
    combined_events = combined_result.pop("events", None)
    rows.append(dict(slot=-1, port=0, moves=str(combined), **combined_result))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"m4_ready_start_trials.csv", index=False)
    records = []
    for (slot, port), (_, floor, writes) in reference.items():
        for w in writes:
            j = jobs[w.job]
            records.append(dict(fault_slot=slot, failed_port=port+1, job=j.index,
                                release_slot=j.release, scheduled_slot=j.start_slot,
                                available_advance_slots=j.start_slot-j.release,
                                current_ready_s=w.ready-slot*300., required_bytes=sum(b for _, b in w.shards),
                                current_event_floor_s=floor,
                                combined_event_floor_s=combined_events[slot, port][1] if combined_events else floor))
    pd.DataFrame(records).to_csv(OUT/"m4_ready_start_jobs.csv", index=False)
    print("single or tied moves", frame.iloc[:-1].status.value_counts().to_dict(), flush=True)
    print("base lower bound", base_floor, "combined", combined, combined_result, flush=True)
    if combined and combined_result["status"] == "retained":
        plan = np.load(OUT/f"assign_{TAG}.npz")["plan"].copy()
        for j, s in combined:
            if plan[j, 0] != j:
                raise ArithmeticError("Job identity mismatch")
            plan[j, 2] = s
        task_state(plan, base())
        np.savez_compressed(OUT/"assign_M4readyStarts.npz", plan=plan)
        return plan
    return None


def meter(plan):
    """Use the same peak-current, flexibility, reserve and network contracts as the formal policy."""
    inputs=base()
    data=dict(np.load(OUT/f"day_{POLICY}.npz"))
    chip=np.load(OUT/f"device_mission_{POLICY}.npz")
    reference=actual_power(np.load(OUT/f"day_{SOURCE}.npz"),np.load(OUT/f"device_mission_{SOURCE}.npz"))
    state,fee=task_state(plan,inputs)
    action,msg=firm_banks(plan,state,fee,data,chip,reference,standing_power(),inputs[1])
    refit=action is not None
    if not refit:
        # Still replay the physically available existing controls and meter any tradeoffs.
        original=np.load(OUT/f"day_{TAG}.npz")
        _,hot=derive_floors(state,inputs[1]["inference"])
        action=(plan,original["battery"],original["energy"],hot)
    tag="M4readyStarts"
    day,events=issue_action(action,tag,"m4_ready",inputs)
    power=actual_power(day,np.load(OUT/f"device_mission_{tag}.npz"))
    table=pd.read_csv(OUT/"m4_firm_fault_cases.csv").set_index(["fault_slot","failed_port"])
    new=events.set_index(["fault_slot","failed_port"]).reindex(table.index)
    if len(new)!=18 or new.all_restored.isna().any():
        raise ArithmeticError("Outage replay lacks paired cases")
    result=dict(bank_refit=refit,solver_status="solved" if refit else str(msg),total_jobs=len(plan),
                total_server_slots=day["saved"].sum(),restored=int(new.all_restored.sum()),
                healthy_shortfall_server_s=new.healthy_due_shortfall_server_s.max(),
                mean_s=np.where(new.all_restored,new.last_durable_s,1800.).mean(),
                previous_mean_s=np.where(table.all_restored,table.last_durable_s,1800.).mean(),
                flex_kWh=np.maximum(standing_power()-power,0.).sum()/12.,
                ramp_p95_kW=np.percentile(abs(np.diff(power)),95),
                peak_dc_A=np.max(abs(day["load"]-day["battery"]))/.8)
    pd.DataFrame([result]).to_csv(OUT/"m4_ready_dispatch_check.csv",index=False)
    print(result,flush=True)


def recourse_diagnostics():
    """Locate the binding dispatch terms after retiming; physical hardware stays fixed."""
    from current_economic_recourse import storage_plan
    from commutation_losses import Curves
    from m4_service_frontier import physics
    from inputs import DT
    inputs=base(); price=inputs[1]["price"]
    original=np.load(OUT/f"day_{SOURCE}.npz")
    reference=actual_power(original,np.load(OUT/f"device_mission_{SOURCE}.npz"))
    incumbent=np.load(OUT/f"day_{POLICY}.npz")
    plan=np.load(OUT/"assign_M4readyStarts.npz")["plan"]
    state,fee=task_state(plan,inputs)
    firm=np.load(OUT/f"day_{TAG}.npz")
    pt=np.load(OUT/f"device_mission_{TAG}.npz")
    service=standing_power()
    target=DT*np.maximum(service-reference,0.).sum()
    original_steps=abs(np.diff(reference))
    budget=int(.05*len(original_steps))
    def largest(x):
        return np.argsort(-abs(np.diff(x)),kind="stable")[:budget]
    old_mask=largest(reference)
    deviations=(state["load"]-firm["load"]).sum(1)
    adaptive_positions=np.unique(np.r_[old_mask,largest(reference+deviations),
                                       largest(deviations),np.flatnonzero(np.diff(price)!=0.)])
    common=dict(min_bank_kWh=43.5)
    ramps=dict(max_grid_step=.875*original_steps.max(),ordinary_grid_step=np.percentile(original_steps,95)/32.)
    delivery=dict(release_contract=(service,service>reference,target))
    amp=np.max(abs(incumbent["load"]-incumbent["battery"]))+1e-6
    # The second peak is the hardware-rated current budget at a port (450 kW),
    # used only to find why the achieved much tighter operating envelope binds.
    floor,hot=derive_floors(state,inputs[1]["inference"])
    loss=actual_power(firm,pt)-(firm["load"]-firm["battery"]).sum(1)
    forecast=dict(state,pg=reference)
    patterns=[("fixed",dict(step_windows=old_mask,**ramps)),
              ("load_change",dict(step_windows=largest(reference+deviations),**ramps)),
              ("within_existing_variation_budget",dict(ramp_contract=False)),
              ("relocated_steps",dict(selectable_steps=adaptive_positions,search_seconds=45.,**ramps))]
    rows=[]
    for rule,limits in patterns:
        for label,cap,extra in (("current_and_delivery",amp,delivery),
                                ("current",amp,{}),
                                ("delivery",450.,delivery)):
            # Only a solution with both of the original operating contracts can qualify.
            if rule=="relocated_steps" and label!="current_and_delivery":
                continue
            solution,message=storage_plan(state["load"],price,forecast,loss,cap,"cash",floor,
                                          **common,**limits,**extra)
            row=dict(ramp_policy=rule,contracts=label,status="solved" if solution is not None else message)
            if solution is not None:
                b,e,cash,proxy=solution
                more_loss,temp,damage,decay=physics(state["load"],b,Curves())
                power=(state["load"]-b).sum(1)+more_loss
                row.update(cost_without_standby_USD=DT*power@price/1000.+fee+.012*DT*abs(b).sum(),
                           min_energy_kWh=e.min(),flex_kWh=DT*np.maximum(service-power,0.).sum(),
                           current_A=abs(state["load"]-b).max()/.8,ramp_p95_kW=np.percentile(abs(np.diff(power)),95),
                           decay_s=decay,peak_C=temp.max(),damage_x1e4=damage.sum()*1e4)
                if label=="current_and_delivery" and rule!="within_existing_variation_budget":
                    np.savez_compressed(OUT/f"m4_ready_{rule}_banks.npz",battery=b,energy=e)
            rows.append(row)
            print(rule,label,row["status"],row.get("ramp_p95_kW"),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"m4_ready_bank_constraints.csv",index=False)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--meter-only",action="store_true")
    parser.add_argument("--bank-diagnostic",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.bank_diagnostic:
            recourse_diagnostics()
            raise SystemExit(0)
        plan=np.load(OUT/"assign_M4readyStarts.npz")["plan"] if args.meter_only else run()
        if plan is not None:
            meter(plan)
            if not args.meter_only:
                recourse_diagnostics()
