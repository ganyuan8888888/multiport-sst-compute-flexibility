"""Keep earlier durable-work promises while reoptimizing power and the remaining training jobs."""
from dataclasses import replace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import normal,read_plan
from commutation_losses import Curves
from dispatch import base
from historical_daily_optimization import task_state
from inputs import OUT
from m4_checkpoint_policy import last_writes
from m4_checkpoint_service import lower_bound
from fabric import DirectedTopology
from preventive_voltage_response import derive_floors,verify_endpoints
from r5_causal_bank_control import solve,UPDATE
from r5_deadline_dispatch import handoff
from r5_joint_placement import improve
from r5_policy_meter import TAG
from r5_request_feedback import startup_meter
from r5_request_load import metered_cases
from r5_routed_dispatch import common_standing,issue,settle
from r6_policy_decisions import evaluate
from r6_request_replay import collect
from standby_gang_predecessor import SLOTS


def claims(hist,physical_fabric):
    rows={}
    for slot in SLOTS:
        for port in range(3):
            writes=last_writes(hist,slot,port)
            work={j.index:(hist[2].at(j.index,slot*300.)[0],
                           hist[2].at(j.index,(slot+6)*300.)[0]) for j in hist[0] if j.port==port}
            rows[slot,port]=({j:v for j,v in work.items() if v[1]>v[0]+1.e-8},
                             lower_bound(writes,physical_fabric,slot))
    return rows


def run():
    ctx=base();curves=Curves();fabric=DirectedTopology.cluster()
    actual,p99=metered_cases()["routed"];measured=startup_meter(UPDATE);standing=common_standing()
    with np.load(OUT/f"assign_{TAG}.npz") as packet:
        original=packet["plan"]
    previous=normal(TAG,save=False);committed=claims(previous,fabric)
    adjusted=improve(original,ctx)
    jobs=[replace(previous[0][int(j)],port=int(p),start_slot=int(s)) for j,p,s in adjusted]
    after=claims(normal(TAG,save=False,scheduled_jobs=jobs,deadline_tail=True),fabric)
    # Protect already-promised work at each port for every possible outage.
    # If the cheaper training reassignment would make the certified storage deadline later,
    # dispatch the incumbent placement, retaining full electrical optimization in either case.
    movable=all(after[k][0]==committed[k][0] and after[k][1]<=committed[k][1]+1.e-7 for k in committed)
    plan=adjusted if movable else original
    state,_=task_state(plan,ctx)
    shifts,_=handoff(plan,read_plan(TAG))
    rows=[]
    for control in ("voltage","tariff"):
        tag="M4FirmCheckpoint"+control.title()
        result,reason=solve(ctx,plan,state,shifts,control,actual[:UPDATE],curves,measured)
        if result is None:
            rows.append(dict(schedule=tag,status=reason))
            continue
        bank,energy,forecast,first,second,commands=result
        issue("M4",tag,plan,(bank,energy),actual,np.zeros(288),shifts,"routed",adjust_q=True)
        day=dict(np.load(OUT/f"day_{tag}.npz"))
        _,heat=derive_floors(day,ctx[1]["inference"])
        cert=verify_endpoints(day,ctx[1]["inference"],bank,energy,heat)
        cert.to_csv(OUT/f"r5_firm_checkpoint_{control}_certificate.csv",index=False)
        if (cert.recovery_slack.min()<0 or cert.winding_headroom_A.min()<0 or cert.phase_headroom_rad.min()<0 or
                cert.decay_bound_s.min()<6 or cert.peak_junction_bound_C.max()>88):
            rows.append(dict(schedule=tag,status="failed physical endpoint certificate"))
            continue
        normal_row,slots=settle("M4",tag,standing,p99)
        slots.to_csv(OUT/f"r5_firm_checkpoint_{control}_slots.csv",index=False)
        prefix=f"r6_firm_checkpoint_{control}"
        evaluate("M4",tag,prefix)
        collect(prefix,{"M4":tag})
        fault=pd.read_csv(OUT/f"{prefix}_metrics.csv").iloc[0]
        rows.append(dict(normal_row,status="replayed",changed_job_placements=int(np.any(original!=plan,axis=1).sum()),
                         cheaper_placement_admitted=movable,complete_events=int(fault.complete),
                         recovery_s=fault.metric_1,fault_C=fault.metric_8,postfault_reserve=fault.metric_9))
    output=pd.DataFrame(rows)
    output.to_csv(OUT/"r5_firm_checkpoint_trials.csv",index=False)
    print(output.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
