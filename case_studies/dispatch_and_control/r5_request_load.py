"""Map occupied inference pools to electrical duty using the same meter for every policy."""
import numpy as np
import pandas as pd
from inputs import OUT


def busy_fraction(requests):
    """Union of prefill/decode intervals at each pool, clipped to the billed day.

    InferencePool charges all reserved GPUs while a pool serves a batch. Its
    queue starts no electrical work until prefill admission. Overlapping
    requests use one energized pool and must not be counted several times.
    """
    width=300.
    edges=np.arange(289)*width
    occupied=np.zeros((288,3))
    for port,group in requests.groupby("port"):
        start=group.prefill_start_s.to_numpy()
        end=group.finish_s.to_numpy()
        if (end<start).any():
            raise ValueError("Inference completion precedes admission")
        starts=np.sort(start)
        ends=np.sort(end)
        # The step function is positive exactly when the pool serves a batch.
        ticks=np.unique(np.clip(np.concatenate((edges,starts,ends)),0.,edges[-1]))
        left=ticks[:-1]
        live=np.searchsorted(starts,left,side="right")-np.searchsorted(ends,left,side="right")
        if (live<0).any():
            raise ArithmeticError("Unbalanced inference intervals")
        occupied[:,int(port)]=np.bincount((left//width).astype(int),
            weights=(live>0)*np.diff(ticks),minlength=288)/width
    if np.any(occupied<0) or np.any(occupied>1.+1e-9):
        raise ArithmeticError("Pool active longer than a metered slot")
    return np.clip(occupied,0,1)


def metered_cases():
    """Read the verified slot meter used by the controllers, without retaining request logs."""
    path=OUT/"r5_metered_request_load.csv"
    traces=[OUT/(stem+"_requests.parquet") for stem in ("inference","r5_causal_inference")]
    if not path.is_file() or any(not trace.is_file() or trace.stat().st_mtime_ns>path.stat().st_mtime_ns for trace in traces):
        return load_cases()
    table=pd.read_csv(path,float_precision="round_trip")
    common=np.load(OUT/"day_input.npz")["inference"]
    if set(table.route)!={"fixed","routed"} or len(table)!=2*common.size:
        raise ValueError("Incomplete inference duty ledger")
    observations={}
    for route,rows in table.groupby("route"):
        duty=rows.pivot(index="slot",columns="port",values="busy_fraction")
        seats=rows.pivot(index="slot",columns="port",values="reserved_servers")
        if list(duty.index)!=list(range(288)) or list(duty.columns)!=[1,2,3] or not np.array_equal(seats.to_numpy(),common):
            raise ValueError("Reserved capacity or service intervals differ")
        values=duty.to_numpy()
        if not np.isfinite(values).all() or np.any((values<0)|(values>1)) or rows.P99_s.nunique()!=1:
            raise ValueError("Invalid metered duty or latency")
        observations[route]=(values,float(rows.P99_s.iloc[0]))
    return observations


def load_cases(rerun=False):
    from inference_service import simulate_day
    from r5_service_evidence import selector
    seats=np.load(OUT/"day_input.npz")["inference"]
    names={"fixed":"inference","routed":"r5_causal_inference"}
    observations={}
    for route,prefix in names.items():
        path=OUT/(prefix+"_requests.parquet")
        if rerun or not path.is_file():
            records=simulate_day(seats,None if route=="fixed" else selector,output_prefix=prefix)
        else:
            records=pd.read_parquet(path)
        records=records.sort_values("request").reset_index(drop=True)
        keys=records[["request","arrival_s","context_tokens","output_tokens"]]
        if observations:
            pd.testing.assert_frame_equal(identity,keys,check_exact=True)
        else:
            identity=keys
        fraction=busy_fraction(records)
        if (fraction[seats==0]>1e-8).any():
            raise ArithmeticError("Inference executed without a reserved GPU")
        counter=OUT/(prefix+"_occupancy.csv")
        if counter.is_file():
            recorded=pd.read_csv(counter).set_index("port").reindex(range(3))
            expected=(seats*fraction).sum(0)*300.*8.
            if np.max(abs(recorded.billed_gpu_s.to_numpy()-expected))>1.e-4:
                raise ArithmeticError("Queue engine and independent electrical duty counter disagree")
        observations[route]=(fraction,float(records.latency_s.quantile(.99)))
    return observations


if __name__=="__main__":
    from dispatch import base
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument("--rerun",action="store_true")
    cases=load_cases(cli.parse_args().rerun)
    _,di,_,increment=base()
    rows=[]
    for route,(fraction,latency) in cases.items():
        active=.86*fraction*di["inference"]
        for t in range(288):
            for p in range(3):
                rows.append((route,t,p+1,di["inference"][t,p],fraction[t,p],active[t,p]*increment[p],latency))
    pd.DataFrame(rows,columns=["route","slot","port","reserved_servers","busy_fraction",
        "incremental_power_kW","P99_s"]).to_csv(OUT/"r5_metered_request_load.csv",index=False)
