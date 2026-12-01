"""Meter the admitted day-ahead schedules against request, electrical and timing ledgers."""
import numpy as np
import pandas as pd

from checkpoints import read_plan
from inputs import OUT

METHODS = ("M1", "M2", "M3", "M4")
SCHEDULES = {m: m + "NativeRequest" for m in METHODS[:3]}
SCHEDULES["M4"] = "M4VoltageExchange"


def csv(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")


def collect_normal(schedules=None,clock_prefix="r5_admitted",output_name="r5_admitted_normal_metrics.csv"):
    schedules=SCHEDULES if schedules is None else schedules
    native=csv("r5_request_native_metrics")
    candidate=csv("r5_request_bank_iterations")
    chosen=candidate[(candidate.schedule==schedules["M4"]) & (candidate.status=="replayed")]
    data=pd.concat([native,chosen],ignore_index=True).set_index("method",verify_integrity=True)
    clocks=csv(clock_prefix+"_complete_clocks")
    common=np.load(OUT/"day_input.npz")["inference"]
    for method,tag in schedules.items():
        if data.at[method,"schedule"]!=tag:
            raise ValueError("Cost belongs to a different schedule")
        with np.load(OUT/f"day_{tag}.npz") as day:
            used=np.zeros_like(common)
            for job in read_plan(tag):
                used[job.start_slot:job.start_slot+job.duration,job.port]+=job.servers
            np.testing.assert_array_equal(day["seats"]-used,common)
        controls=clocks[clocks.method.eq(method) & clocks.schedule.eq(tag)]
        if sorted(controls.repeat)!=[0,1,2] or controls.max_command_error.max()>3e-5:
            raise ValueError("Clock or replay identity failed")
        fast=csv("r5_coupled_fast_"+tag).iloc[0]
        if fast.schedule!=tag or fast.method!=method:
            raise ValueError("Service or spectrum belongs to a different schedule")
        for key in ("metric_3","metric_10"):
            data.at[method,key]=float(fast[key])
        data.at[method,"metric_15"]=1000*controls.complete_optimization_s.quantile(.95)
    shared=csv("r5_shared_router_check").iloc[0]
    if not shared.request_and_service_rows_identical or shared.requests!=303792:
        raise ArithmeticError("Shared-router attribution has a different service cohort")
    from r5_causal_bank_control import SIZED,VARIANTS,pool_policy
    key=next((k for k in SIZED if VARIANTS[k]==schedules["M4"]),None)
    if key is None:latency=shared.P99_s
    else:
        rec=pd.read_parquet(OUT/("r5_active_"+pool_policy(key)+"_requests.parquet"),columns=["latency_s"],use_threads=False)
        if len(rec)!=303792:raise ArithmeticError("Incomplete request ledger")
        latency=rec.latency_s.quantile(.99)
    if abs(latency-data.at["M4","metric_4"])>1e-9:raise ArithmeticError("Issued latency differs from its request ledger")
    data=data.loc[list(METHODS),["schedule"]+[f"metric_{i}" for i in range(1,16)]+
                  ["delay_USD","migration_USD","throughput_USD","station_kWh","bank_kWh"]]
    fees=data.metric_2+data.delay_USD+data.migration_USD+data.throughput_USD
    np.testing.assert_allclose(fees,data.metric_1,rtol=0,atol=1e-8)
    data.to_csv(OUT/output_name)
    return data


if __name__ == "__main__":
    print(collect_normal().to_string())
