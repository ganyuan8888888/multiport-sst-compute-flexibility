"""Evaluate the four controllers independently; plant observers may access all states."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from checkpoints import normal
from m4_checkpoint_policy import issued_reservations
from m4_fault_recourse import balance_after_trip
from rack_transfer import rack_loads,decide_fault
from mission_domain_trials import fault_missions
from standby_gang_predecessor import SLOTS,prospective_cost,select_mask
from r5_policy_meter import TAG
from r6_zero_recovery import ReservedSeats
from fabric import DirectedTopology
from m4_checkpoint_policy import last_writes
from m4_checkpoint_service import lower_bound
from r6_rack_positions import fixed_mask
from task_recovery import PortRecovery

METHODS={"M1":"M1","M2":"M2","M3":"M3thermalAllocation","M4":TAG}
PLANNED=9
EXTERNAL=("energy","load","battery","pg","node","v","q","bank_power_kW","feeder_source_pu")


def external_view(plant):
    return (plant[0],plant[1],plant[2],{k:plant[3][k] for k in EXTERNAL if k in plant[3]})


def evaluate(m,tag=None,prefix="r6_policy",port_work=None):
    with threadpool_limits(1):
        tag=METHODS[m] if tag is None else tag
        control=m
        plant=rack_loads(tag)
        ledger=normal(tag,save=False)
        physical_fabric=DirectedTopology.cluster()
        masks=None;external=None;extras={};audit=[]
        if m=="M4":
            masks={s:select_mask(prospective_cost(s,plant,ledger),PLANNED) for s in SLOTS}
            extras=dict(bank_policy=balance_after_trip,checkpoint_plan=issued_reservations,
                        placement_factory=partial(ReservedSeats,"deadline"))
        elif m in ("M1","M2"):
            # Enforce the information boundary at the adapter. These variables
            # contain terminal meters, battery SOC and public connection limits.
            external=external_view(plant)
            extras["decision_view"]=external_view
        jobs={j.index:j for j in ledger[0]}
        for s in SLOTS:
            for p in range(3):
                if external is not None:
                    restricted=decide_fault(control,s,p,external)
                    original=decide_fault(control,s,p,plant)
                    if (tuple(restricted[0])!=tuple(original[0]) or tuple(restricted[1])!=tuple(original[1])
                        or not np.array_equal(restricted[4],original[4])):
                        raise ArithmeticError("A baseline decision changed when hidden SST states were removed")
                    arm,route,_,_,_=restricted
                else:
                    override=None if masks is None else masks[s]
                    arm,route,_,_,_=decide_fault(control,s,p,plant,override=override)
                writes=last_writes(ledger,s,p)
                # Give each task an immediately available full-speed gang, including
                # all work since its actual arrival; ignore all communication delays.
                release_floor=max([0.]+[(jobs[w.job].release-s)*300.+w.work/jobs[w.job].servers for w in writes])
                floor=lower_bound(writes,physical_fabric,s)
                audit.append(dict(method=m,fault_slot=s,failed_port=p+1,decision_model=control,
                    mask_A=arm[0],mask_B=arm[1],mask_C=arm[2],route=repr(tuple(route)),
                    cross_method_plan_inputs=0,configured_from_own_recovery_forecast=m=="M4",
                    decision_inputs=",".join(sorted(external[3])) if external is not None else "own_plant_and_issued_task_ledger",
                    same_terminal_route_and_battery=True if external is not None else None,
                    target_jobs=len(writes),required_checkpoint_bytes=sum(size for w in writes for _,size in w.shards),
                    release_only_compute_floor_s=release_floor,native_store_floor_s=floor))
        name=f"{prefix}_{m}_missions.csv"
        z=fault_missions((tag,),name,policy=control,rack_masks=masks,port_work=port_work,**extras).assign(method=m)
        if len(z)!=18 or z.duplicated(["failed_port","fault_slot"]).any():raise ArithmeticError("Missing event")
        log=pd.DataFrame(audit).merge(z,on=["method","fault_slot","failed_port"],validate="one_to_one")
        log["native_bound_valid"]=(log.native_jobs==log.affected_jobs)&log.all_restored
        log["observed_s"]=np.where(log.all_restored,log.last_durable_s,1800.)
        log.loc[~log.native_bound_valid,"native_store_floor_s"]=np.nan
        if (log.native_store_floor_s>log.observed_s+1e-7).any() or (log.release_only_compute_floor_s.clip(upper=1800)>log.observed_s+1e-7).any():
            raise ArithmeticError("A physical lower bound exceeded actual service")
        z.assign(schedule=tag).to_csv(OUT/f"{prefix}_{m}_cases.csv",index=False)
        log.assign(schedule=tag).to_csv(OUT/f"{prefix}_{m}_decisions.csv",index=False)
        print(m,z.all_restored.sum(),log.observed_s.mean(),flush=True)


def measure_fixed_preparation(method,tag=None):
    """Apply two common initial configurations to the same issued jobs and controllers."""
    tag=METHODS[method] if tag is None else tag
    plant=rack_loads(tag)
    history=normal(tag,save=False)
    planning=external_view(plant) if method in ("M1","M2") else plant
    rows=[]
    for level in (0,PLANNED):
        mask=fixed_mask(level)
        for slot in SLOTS:
            for port in range(3):
                _,route,held,_,_=decide_fault(method,slot,port,planning,override=mask)
                operating=planning[3]
                options={}
                if method=="M4":
                    operating=balance_after_trip(plant[3],plant[0],port,slot,route,held)
                    options.update(checkpoint_reservation=issued_reservations(history,slot,port),
                                   recovery_placement=ReservedSeats("deadline"))
                worker=PortRecovery(tag,port,slot,6,history,wiring=(route,held,plant[0]),
                                    operating_day=operating,controller=method,**options)
                event=worker.run()[0]
                event.update(method=method,common_active_racks=level,schedule=tag)
                rows.append(event)
    return rows


def matched_preparations():
    with ProcessPoolExecutor(max_workers=4) as pool:
        events=pd.DataFrame([event for batch in pool.map(measure_fixed_preparation,METHODS) for event in batch])
    groups=["common_active_racks","method"]
    if len(events)!=144 or events.duplicated([*groups,"fault_slot","failed_port"]).any():
        raise ArithmeticError("Expected two common configurations and eighteen events per method")
    events["observed_s"]=np.where(events.all_restored,events.last_durable_s,1800.)
    events.to_csv(OUT/"r6_policy_matched_cases.csv",index=False)
    view=events.groupby(groups).agg(cases=("all_restored","size"),fully_restored=("all_restored","sum"),
        owed_server_s=("initial_debt_server_s","sum"),unfinished_server_s=("final_debt_server_s","sum"),
        observed_s=("observed_s","mean")).reset_index()
    view["work_recovered_pct"]=100*(1-view.unfinished_server_s/view.owed_server_s)
    view.to_csv(OUT/"r6_policy_matched_summary.csv",index=False)


def write_checkpoint_details(events):
    capacity=DirectedTopology.cluster().capacity["checkpoint-io"]
    rows=[]
    for method,tag in METHODS.items():
        history=normal(tag,save=False)
        jobs={job.index:job for job in history[0]}
        for event in events.loc[events.method==method].itertuples():
            at=300.*event.fault_slot
            required=last_writes(history,event.fault_slot,event.failed_port-1)
            total_bytes=0.
            total_work=0.
            for write in required:
                job=jobs[write.job]
                size=sum(volume for _,volume in write.shards)
                due_work=history[2].at(job.index,at+1800.)[0]-history[2].at(job.index,at)[0]
                total_bytes+=size
                total_work+=due_work
                rows.append(dict(method=method,fault_slot=event.fault_slot,failed_port=event.failed_port,
                    job=job.index,release_s=300.*job.release,issued_start_s=300.*job.start_slot,
                    servers=job.servers,checkpoint=write.checkpoint,ready_after_isolation_s=write.ready-at,
                    remaining_server_s=due_work,checkpoint_bytes=size,shards=len(write.shards),
                    shared_store_payload_B_s=capacity))
            if (len(required)!=event.affected_jobs or not np.isclose(total_bytes,event.required_checkpoint_bytes,rtol=1e-12)
                or abs(total_work-event.initial_debt_server_s)>1e-6):
                raise ArithmeticError("Per-job checkpoint ledger disagrees with its fault event")
    pd.DataFrame(rows).to_csv(OUT/"r6_policy_checkpoint_jobs.csv",index=False)


def combine():
    for kind in ("missions","cases","decisions"):
        data=pd.concat([pd.read_csv(OUT/f"r6_policy_{m}_{kind}.csv",float_precision="round_trip").assign(method=m) for m in METHODS],ignore_index=True)
        if len(data)!=(8640 if kind=="missions" else 72):raise ArithmeticError(kind)
        data.to_csv(OUT/f"r6_policy_{kind}.csv",index=False)
    write_checkpoint_details(data)
    z=data.groupby("method").agg(cases=("all_restored","size"),entirely_restored=("all_restored","sum"),
        initial=("initial_debt_server_s","sum"),unfinished=("final_debt_server_s","sum"),
        restoration_s=("observed_s","mean"),ideal_release_compute_s=("release_only_compute_floor_s","mean"),
        native_bound_count=("native_bound_valid","sum"),native_checkpoint_floor_s=("native_store_floor_s","mean")).reset_index()
    z["recovery_pct"]=100*(1-z.unfinished/z.initial)
    z.to_csv(OUT/"r6_policy_summary.csv",index=False)
    print(z.to_string(index=False),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--matched-only",action="store_true")
    if not parser.parse_args().matched_only:
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(evaluate,METHODS))
        combine()
    matched_preparations()
