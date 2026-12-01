"""Counterfactual single-port outages on the two R7 dated operating policies."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import normal, read_plan
from fabric import DirectedTopology
from historical_daily_optimization import grid_control, task_state
from inputs import OUT
from m4_checkpoint_policy import issued_reservations
from mission_operating_atlas import background_records
from r6_zero_recovery import ReservedSeats
from r7_checkpoint_shares import build_policy, healthy_writes
from r7_online_models import radial
from r7_paired_days import DATE_TAG, DEST, METHODS, DatedExperiment, project
from r7_paired_faults import SLOTS
from r7_safety_replay import write_table
from r7_three_rack_design import recourse
from rack_transfer import rack_loads, TransferEquipment
from requalified_normal import CASES
from task_recovery import PortRecovery


@lru_cache(maxsize=1)
def inputs():
    return (DatedExperiment(compiled=True), background_records(),
            pd.read_csv(OUT/"r7_three_rack_layout.csv").set_index("slot"),
            pd.read_csv(OUT/"r7_checkpoint_deployed_rules.csv").set_index(["slot","port"]))


@lru_cache(maxsize=4)
def fixed_plan(method):
    exp = inputs()[0]
    fixed = exp.fixed(method)
    tag = CASES[method]
    plan = np.load(OUT/("assign_"+tag+".npz"))["plan"]
    jobs = read_plan(tag, plan=plan)
    with np.load(OUT/("assign_"+tag+".npz")) as archive:
        tail = bool(archive["deadline_tail"]) if "deadline_tail" in archive else False
    return fixed, plan, jobs, tail


def dated_plant(index, method, group):
    exp, records, _, _ = inputs()
    date,bp,bq=records[index]
    idle_difference = (9-3)*TransferEquipment().armed_standby_w/1000.
    if group == "settled":
        fixed, plan, jobs, tail = fixed_plan(method)
        p, request, node, _, battery, energy, day, temperature, _ = fixed
        p=p-idle_difference
        q,v,_=project(p,request,bp,bq,node,radial)
        tag=CASES[method]
    else:
        tag=DATE_TAG[method]
        with np.load(DEST/(date+"_"+method)/"decision.npz") as a:
            plan, battery, energy, temperature = (a[k] for k in ("plan","battery","energy","junction_C"))
            p=a["site_kW"]-idle_difference
        node=int(np.load(OUT/("day_"+tag+".npz"))["node"])
        q,v,_=grid_control(p,bp,bq,node,radial)
        jobs=read_plan(tag,plan=plan)
        day,_=task_state(plan,exp.inputs)
        tail=False
    day=dict(day,battery=battery,energy=energy,Tj=temperature.max(axis=2),
             node=node,pg=p,q=q,v=v,feeder_background_p=bp,feeder_background_q=bq)
    plant=rack_loads(tag,operating_day=day,scheduled_jobs=jobs)
    topo=DirectedTopology.cluster(uplink_gbps=200.,checkpoint_gbps=80.)
    history=normal(tag,save=False,scheduled_jobs=jobs,topology=topo,deadline_tail=tail)
    return plant,history,sha256(np.asarray(plan,dtype="<i8").tobytes()).hexdigest()


def evaluate_case(case):
    index,method=case
    with threadpool_limits(1):
        _, records, layout, rules = inputs()
        slot = int(SLOTS[index%len(SLOTS)])
        date = records[index][0]
        positions = tuple(int(layout.loc[slot,"mask_"+s]) for s in "ABC")
        if sum(bin(k).count("1") for k in positions)!=3:
            raise ArithmeticError("Common reserve mismatch")
        cache={}
        rows=[]
        for group in ("settled","reoptimized"):
            plant,history,plan_id=dated_plant(index,method,group)
            for port in range(3):
                wire=recourse(method,plant,slot,port,positions,cache)
                reserved=method=="M4" and layout.loc[slot,"mode_"+"ABC"[port]]=="reserved"
                weights=issued_reservations(history,slot,port) if reserved else {}
                policy=None
                order="deadline"
                if method=="M4" and (slot,port) in rules.index:
                    rule=rules.loc[(slot,port)]
                    order=rule.order
                    policy=build_policy(healthy_writes(history,slot,port),
                                        (rule.healthy_share,rule.restore_share,rule.commit_share,order))
                    policy.allow_refresh=bool(rule.allow_refresh)
                def run(prefix):
                    return PortRecovery(CASES[method],port,slot,6,history,link_scale=1.,wiring=wire,
                        operating_day=plant[-1],controller=method,checkpoint_reservation=weights,
                        recovery_placement=ReservedSeats(order) if reserved else None,
                        bandwidth_policy=policy,resume_idle_prefix=prefix).run()[0]
                outcome=run(True)
                fields=("final_debt_server_s","interrupted_service_server_s","healthy_due_shortfall_server_s",
                        "last_durable_s","restored_payload_GB")
                checks=index in (0,29)
                if checks:
                    original=run(False)
                    np.testing.assert_allclose([original[c] for c in fields],[outcome[c] for c in fields],
                                               atol=2e-6,rtol=1e-12)
                ok=bool(max(outcome[c] for c in fields[:3])<=1e-6)
                rows.append(dict(date=date,group=group,method=method,slot=slot,port=port+1,plan_sha256=plan_id,
                                 mask_A=positions[0],mask_B=positions[1],mask_C=positions[2],
                                 full_prefix_check=checks,restored=ok,**{c:outcome[c] for c in fields}))
        return rows


def main():
    dates=sorted(pd.read_csv(OUT/"r7_paired_days.csv").date.unique())
    if len(dates)!=30: raise ArithmeticError("Expected the original 30 dates")
    cases=[(i,m) for i in range(len(dates)) for m in METHODS]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, batch in enumerate(pool.map(evaluate_case,cases),1):
            rows.extend(batch)
            if i%12==0: print(i,"of",len(cases),"paired method-dates",flush=True)
    f=pd.DataFrame(rows)
    if (len(f)!=720 or f.duplicated(["date","group","method","port"]).any() or
        not f.groupby(["date","group","method"]).port.nunique().eq(3).all() or
        (f.groupby(["date","port"])[["slot","mask_A","mask_B","mask_C"]].nunique()!=1).any(axis=None)):
        raise ArithmeticError("Unpaired N-1 experiment")
    write_table(f,"forward_days")
    daily=f.groupby(["date","group","method"]).restored.all()
    print((~daily).groupby(["group","method"]).sum())


if __name__=="__main__":
    main()
