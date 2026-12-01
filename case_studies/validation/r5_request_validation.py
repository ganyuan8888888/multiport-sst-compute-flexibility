"""Independent source-trace, high-frequency and hardware checks for one operational schedule."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal
from electrical import device
from inputs import OUT
from r5_native_request_controls import NATIVE
from requalified_normal import fast
from thermal import RTH,TAU,RSINK,TSINK


def measure(trial):
    method,tag=trial
    with threadpool_limits(1):
        g=fast(method,tag,output_prefix="r5_coupled_fast_"+tag,remeasure=True,use_held_design=True)
    energy=300.*sum(g["band_"+k+"_kW2"] for k in ("low","mid","high"))
    if min(g["power_guard_kW"],g["slew_guard_kW_s"]) < -1.e-6:raise ArithmeticError("Fast actuator saturated")
    jobs,_,ledger=normal(tag,save=False)
    rows=[]
    for job in jobs:
        due=min(288,job.release+job.slack+job.duration)*300.
        slots=job.servers*min(job.duration,job.checkpoint_slots*np.searchsorted(ledger.times[job.index],86400.,side="right"))
        required=job.servers*job.duration
        target=job.useful(job.duration*300.)
        finish=next(at for at,work in zip(ledger.times[job.index],ledger.work[job.index]) if work>=target-1.e-7)
        rows.append(dict(job=job.index,method=method,schedule=tag,required_slots=required,
                         confirmed_slots=slots,due_s=due,final_ack_s=finish))
    jobs=pd.DataFrame(rows)
    if len(jobs)!=390 or jobs.job.duplicated().any() or (jobs.required_slots<jobs.confirmed_slots).any():raise ArithmeticError("Incomplete job ledger")
    jobs.to_csv(OUT/f"r5_coupled_jobs_{tag}.csv",index=False)
    row=dict(method=method,schedule=tag,metric_3=100.*jobs.confirmed_slots.sum()/jobs.required_slots.sum(),metric_10=energy,
             jobs=len(jobs),complete_jobs=int((jobs.final_ack_s<=86400.).sum()),**g)
    pd.DataFrame([row]).to_csv(OUT/f"r5_coupled_fast_{tag}.csv",index=False)
    print(method,tag,row["metric_3"],row["metric_10"],flush=True)


def thermal_floor():
    # Even at zero winding current the currently specified hard-switching
    # fault model assigns a positive switching loss to every live die.
    ambient=38.;w=float(device(np.asarray(0.),ambient))
    before=48*300.  # earliest of the six contingencies
    t=15.
    jb=w*RTH*(-np.expm1(-before/TAU))
    sink=4*4*RSINK*w*(-np.expm1(-before/TSINK))
    after=jb*np.exp(-t/TAU)+w*RTH*(-np.expm1(-t/TAU))
    cool=sink*np.exp(-t/TSINK)+3*4*RSINK*w*(-np.expm1(-t/TSINK))
    return ambient+after.sum()+cool


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--m4");p.add_argument("--controls",action="store_true")
    args=p.parse_args();pool=dict(NATIVE) if args.controls else {}
    if args.m4:pool["M4"]=args.m4
    for trial in pool.items():
        measure(trial)
