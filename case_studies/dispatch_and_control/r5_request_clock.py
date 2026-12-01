"""Time actual 390-job controls for the issued tables, comparing each output to its replay."""
import argparse
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from commutation_losses import Curves
from dispatch import base
from historical_daily_optimization import grid_control
from inputs import OUT
from m4_batched_surface import BatchLossSurface
from m4_online_thermal import predict
from network import background,select_node
from r5_causal_bank_control import placement,solve,VARIANTS,CONTROL,UPDATE,FEEDBACK,SIZED
from r5_native_request_controls import NATIVE,controls
from r5_request_feedback import startup_meter
from r5_request_load import metered_cases
from r5_routed_dispatch import voltage,standby
from requalified_normal import actual_power


def run(variant,prefix="r5_coupled"):
    tags=dict(NATIVE,M4=VARIANTS[variant])
    data=base();curves=Curves();surface=BatchLossSurface()
    obs=metered_cases()
    predict(np.zeros((1,4)),curves)
    bg=background();node=select_node()[0]
    ramps=np.load(OUT/"reference_M1_training_scenarios.npz")["ramps"]
    first_meter=startup_meter(UPDATE) if variant in FEEDBACK else None
    packets={}
    for m,tag in tags.items():
        day=dict(np.load(OUT/f"day_{tag}.npz"));chips=np.load(OUT/f"device_mission_{tag}.npz")
        p=actual_power(day,chips)+standby(m,day)
        packets[m]=(day,np.load(OUT/f"assign_{tag}.npz")["plan"],p)
    rows=[];order=list(tags)
    with TemporaryDirectory(dir=OUT) as tmp:
        for rep in range(3):
            for method in order[rep:]+order[:rep]:
                day,expected,power=packets[method]
                observed=obs["routed" if method=="M4" else "fixed"][0][:UPDATE].copy()
                begin=perf_counter()
                if method=="M4":
                    plan,state,delta,_=placement(data,tmp,variant.startswith(("joint","regulated")),variant.startswith("regulated_witness"))
                    placed=perf_counter()
                    participation=None
                    if variant in SIZED:
                        from r5_active_pool_trials import sized_case
                        from r5_causal_bank_control import pool_policy
                        duty,_,participation=sized_case(pool_policy(variant))
                        observed=duty[:UPDATE].copy()
                    result,reason=solve(data,plan,state,delta,CONTROL.get(variant,variant),observed,curves,first_meter,participation=participation)
                    if result is None:raise ArithmeticError(reason)
                    b,e,_,s0,s1,_=result
                    phases=dict(placement_s=placed-begin,initial_bank_s=s0,intraday_bank_s=s1)
                else:
                    # Allow the same gap termination on a busy machine. Charge the
                    # full elapsed time and verify the resulting issued decision.
                    plan,b,e,_,phases=controls(method,data,tmp,surface,ramps,observed,budget_s=120.)
                before_q=perf_counter()
                q=(voltage(power,bg,node,fast=variant.startswith("regulated_witness")) if method=="M4" else grid_control(power,bg,bg,node)[0])
                stop=perf_counter()
                errors=[abs(b-day["battery"]).max(),abs(e-day["energy"]).max(),abs(q-day["q"]).max()]
                if len(plan)!=390 or not np.array_equal(expected,plan) or max(errors)>3.e-5:
                    raise ArithmeticError(f"Clock does not reproduce issued control for {method}: {errors}")
                rows.append(dict(repeat=rep,method=method,schedule=tags[method],cohorts=390,
                    **phases,voltage_s=stop-before_q,optimization_s=stop-begin,
                    max_command_error=max(errors)))
                print(method,rep,round(stop-begin,4),flush=True)
    df=pd.DataFrame(rows)
    if len(df)!=12 or df.duplicated(["method","repeat"]).any():raise ArithmeticError("Incomplete clock")
    df.to_csv(OUT/(prefix+"_clocks.csv"),index=False)
    print(df.groupby("method").optimization_s.quantile(.95).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("variant",choices=VARIANTS)
    p.add_argument("--prefix",default="r5_coupled");args=p.parse_args()
    with threadpool_limits(1):run(args.variant,args.prefix)
