"""Attempt a fully safe M4 storage redispatch on days without a supply impossibility certificate."""
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dispatch import energy_dispatch
from historical_daily_optimization import task_state
from inputs import OUT
from mission_operating_atlas import background_records
from preventive_voltage_response import derive_floors
from r7_online_models import radial
from r7_paired_days import DatedExperiment, DEST, feeder, project
from r7_safety_replay import internal_day, write_table
from r7_voltage_response import correct


def import_ceiling(bp, bq, node, solver):
    def ok(power):
        _, v, amps = project(power, np.full(len(power),1250.*1.05),bp,bq,node,solver)
        return (v[:,1:].min(axis=1)>=.9500001) & (v[:,1:].max(axis=1)<=1.05) & (amps.max(axis=1)<=300.)
    lo=np.full(len(bp),-300.)
    hi=np.full(len(bp),900.)
    floor_ok=ok(lo)
    high_ok=ok(hi)
    for _ in range(26):
        mid=.5*(lo+hi)
        admissible=ok(mid)
        lo=np.where(admissible,mid,lo)
        hi=np.where(admissible,hi,mid)
    return np.where(high_ok,900.,np.where(floor_ok,lo,-300.))


def run():
    original=pd.read_csv(OUT/"r7_safety_reactive_response.csv")
    history={date:(bp,bq) for date,bp,bq in background_records()}
    exp=DatedExperiment(compiled=True)
    node=exp.fixed("M4")[2]
    outcomes=[];actions=[]
    for base in original.itertuples(index=False):
        outcome=dict(date=base.date,group=base.group,source_pu=base.source_pu,
                     eligible=False,attempts=0,new_violation=base.new_violation,new_minutes=base.new_minutes,
                     strategy="issued", reasoning="already inside limits",solve_s=0.,cash_USD=np.nan)
        if base.new_violation:
            if base.unavoidable_slots:
                outcome["reasoning"]="certified unavoidable on this date"
            elif base.group=="settled":
                outcome["reasoning"]="active schedule already issued"
            else:
                start=perf_counter()
                outcome.update(eligible=True,reasoning="AC verification did not admit a complete day")
                bp,bq=history[base.date]
                solver=partial(radial,source_pu=base.source_pu)
                limit=import_ceiling(bp,bq,node,solver)
                with np.load(DEST/(base.date+"_M4")/"decision.npz") as saved:
                    day,service=task_state(saved["plan"],exp.inputs)
                    bank=saved["battery"]; price=saved["price"]
                    current_loss=saved["site_kW"]-(day["load"]-bank).sum(1)
                floors,_=derive_floors(day,exp.inputs[1]["inference"])
                for k in range(4):
                    outcome["attempts"]=k+1
                    try:
                        trial,e=energy_dispatch(day["load"],price,"M4",survivor_floor=floors,
                                     ramp_envelope_kw=exp.ramp,merge_floor_rows=True,
                                     net_import_cap=limit-current_loss)
                    except RuntimeError as err:
                        if "infeasible" not in str(err).lower():raise
                        outcome["reasoning"]="storage LP infeasible with retained tasks, ramp and reserve"
                        break
                    p,temp=exp.meter(day,trial)
                    qstart=np.zeros_like(p)
                    q,v,amps=correct(p,qstart,bp,bq,node,base.source_pu,solver)
                    summary=feeder(v,amps)
                    details=internal_day(day,trial,e,temp,exp.inputs[1]["inference"])
                    cash=exp.economic(p,price,service,trial)[0]
                    if not summary["safety_violation"] and not details["internal_bad_slots"] and not details["outside_states"]:
                        outcome.update(new_violation=False,new_minutes=0,strategy="storage and VAR",
                                       reasoning="verified AC, internal and predecessor constraints",cash_USD=cash)
                        for t in range(len(p)):
                            actions.append(dict(date=base.date,source_pu=base.source_pu,slot=t,active_kW=p[t],
                                   reactive_kvar=q[t],v_min=v[t,1:].min(),v_max=v[t,1:].max(),
                                   branch_A=amps[t].max(),**{"bank_"+port:trial[t,i] for i,port in enumerate("ABC")},
                                   **{"energy_"+port:e[t,i] for i,port in enumerate("ABC")}))
                        break
                    current_loss=np.maximum(current_loss,p-(day["load"]-trial).sum(1))
                outcome["solve_s"]=perf_counter()-start
        outcomes.append(outcome)
    f=pd.DataFrame(outcomes)
    write_table(f,"storage_response")
    columns=["date","source_pu","slot","active_kW","reactive_kvar","v_min","v_max","branch_A",
             *["bank_"+p for p in "ABC"],*["energy_"+p for p in "ABC"]]
    write_table(pd.DataFrame(actions,columns=columns),"storage_actions")
    print(f[f.eligible].to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):run()
