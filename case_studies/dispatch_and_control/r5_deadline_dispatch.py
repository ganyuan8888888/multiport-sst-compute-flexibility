"""Advance the last compute segment after its preceding checkpoint is actually durable."""
from dataclasses import replace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal,read_plan
from commutation_losses import one_day
from dispatch import replay_day,base
from inputs import OUT
from m4_firm_policy import TAG as SOURCE
from preventive_voltage_response import derive_floors,verify_endpoints
from r5_service_evidence import job_service

TAG="M4deadlineService"


def handoff(plan, metadata=None):
    metadata=read_plan(SOURCE) if metadata is None else metadata
    jobs=[replace(metadata[int(j)],port=int(p),start_slot=int(s)) for j,p,s in plan]
    _,_,ledger=normal(TAG,save=False,scheduled_jobs=jobs,deadline_tail=True)
    delta=np.zeros((288,3))
    for move in ledger.tail_moves:
        t=int(move["nominal_start_s"]//300);p=move["port"]
        amount=move["servers"]*move["advanced_compute_s"]/300.
        delta[t-1,p]+=amount;delta[t,p]-=amount
        if not move["prior_ready_s"] <= move["prior_ack_s"] < move["nominal_start_s"]:
            raise ArithmeticError("Work advanced without its checkpoint")
    return delta,ledger


def run():
    plan=np.load(OUT/f"assign_{SOURCE}.npz")["plan"]
    old=dict(np.load(OUT/f"day_{SOURCE}.npz"))
    delta,ledger=handoff(plan)
    np.savez_compressed(OUT/f"assign_{TAG}.npz",plan=plan)
    d=replay_day("M4",plan,(old["battery"],old["energy"]),destination=OUT/f"day_{TAG}.npz",phase_adjustment=delta)
    d["recovery_energy_floor"]=old["recovery_energy_floor"]
    np.savez_compressed(OUT/f"day_{TAG}.npz",**d)
    # Meter both the redistributed power and every physical chip with the issued dispatch.
    active=base()[-1]
    np.testing.assert_allclose(d["load"]-old["load"],active*delta,rtol=0,atol=1e-9)
    if not np.allclose(d["load"].sum(0),old["load"].sum(0),rtol=0,atol=1e-9):
        raise ArithmeticError("Daily per-port work or energy changed")
    one_day(TAG)
    inf=np.load(OUT/"day_input.npz")["inference"]
    _,heat=derive_floors(d,inf)
    cert=verify_endpoints(d,inf,d["battery"],d["energy"],heat)
    if (cert.recovery_slack.min()<0 or cert.winding_headroom_A.min()<0 or cert.phase_headroom_rad.min()<0
            or cert.decay_bound_s.min()<6 or cert.peak_junction_bound_C.max()>88):
        raise ArithmeticError("Re-timed handoff failed its electrical or recovery certificate")
    cert.to_csv(OUT/"m4_deadline_endpoint_checks.csv",index=False)
    baseline=normal(SOURCE,save=False)[2]
    frame=pd.DataFrame(ledger.tail_moves)
    if len(frame):
        frame["previous_final_ack_s"]=[baseline.times[j][-1] for j in frame.job]
        frame["actual_final_ack_s"]=[ledger.times[j][-1] for j in frame.job]
        frame["margin_before_midnight_s"]=86400.-frame.actual_final_ack_s
    frame.to_csv(OUT/"m4_deadline_handoffs.csv",index=False)
    pd.DataFrame(ledger.log).to_csv(OUT/"m4_deadline_acknowledgements.csv",index=False)
    job_service(TAG,"r5_deadline")
    print(frame.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):run()
