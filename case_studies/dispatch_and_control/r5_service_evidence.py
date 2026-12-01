"""R5 job completion, tail-latency limits and a causal routing replay at equal resources."""
from bisect import bisect_right

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal
from inference_service import simulate_day, ServiceEnvelope
from inputs import OUT
from m4_firm_policy import TAG
from requalified_normal import CASES


def job_service(m4_tag=TAG, prefix="r5", m3_tag=None):
    """Reconstruct confirmed service from the four real checkpoint ledgers."""
    rows=[]
    common=np.load(OUT/"day_input.npz")["inference"]
    inputs=pd.read_csv(OUT/"jobs.csv")
    methods=dict(CASES,M4=m4_tag)
    if m3_tag is not None:methods["M3"]=m3_tag
    for method,tag in methods.items():
        jobs,_,ledger=normal(tag,save=False)
        with np.load(OUT/f"day_{tag}.npz") as data:
            capacity=data["seats"].copy()
        for job in jobs:
            capacity[job.start_slot:job.stop_slot,job.port]-=job.servers
        if not np.array_equal(capacity,common) or len(jobs)!=len(inputs):
            raise ArithmeticError("Policies differ in the job population or inference reservations")
        for job in jobs:
            required=job.useful(job.duration*300.)
            # The latest admissible start in the assignment is release + slack,
            # and all jobs must finish within the common 24-hour service day.
            due=min(288,job.release+job.slack+job.duration)*300.
            durable_by_due=ledger.at(job.index,due)[0]
            durable_by_day=ledger.at(job.index,86400.)[0]
            completed=next(at for at,work in zip(ledger.times[job.index],ledger.work[job.index]) if work>=required-1e-7)
            writes_by_day=bisect_right(ledger.times[job.index],86400.)
            delivered_slots=job.servers*min(job.duration,job.checkpoint_slots*writes_by_day)
            rows.append(dict(method=method,job=job.index,release=job.release,start=job.start_slot,
                             required_server_slots=job.servers*job.duration,delivered_server_slots=delivered_slots,
                             due_s=due,final_ack_s=completed,required_server_s=required,
                             durable_at_due_server_s=durable_by_due,durable_by_day_server_s=durable_by_day,
                             job_on_time=completed<=due+1e-7,job_by_day=completed<=86400.+1e-7))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/f"{prefix}_durable_job_records.csv",index=False)
    summary=z.groupby("method").agg(jobs=("job","size"),completed_by_day=("job_by_day","sum"),
          completed_by_due=("job_on_time","sum"),required_server_s=("required_server_s","sum"),
          requested_slots=("required_server_slots","sum"),delivered_slots=("delivered_server_slots","sum"),
          saved_by_day=("durable_by_day_server_s","sum"),saved_by_due=("durable_at_due_server_s","sum")).reset_index()
    summary["scheduled_work_confirmed_pct"]=100*summary.delivered_slots/summary.requested_slots
    summary["whole_job_by_day_pct"]=100*summary.completed_by_day/summary.jobs
    summary["whole_job_on_time_pct"]=100*summary.completed_by_due/summary.jobs
    summary["useful_work_by_day_pct"]=100*summary.saved_by_day/summary.required_server_s
    summary["useful_work_on_time_pct"]=100*summary.saved_by_due/summary.required_server_s
    summary.to_csv(OUT/f"{prefix}_job_completion_audit.csv",index=False)
    print(summary.to_string(index=False),flush=True)
    return common


def selector(context, seats, pools):
    # Arrival-time observable features. The immutable request output length
    # is available to the execution engine but is never given to this policy.
    scores=[]
    for i,pool in enumerate(pools):
        if seats[i]<=0:
            continue
        live=len(pool.decode)+1
        prefill=pool.model.prefill_seconds(context,pool.reference)
        lanes=pool.servers*pool.model.prefix_lanes
        waiting=(len(pool.queue)+len(pool.prefill))//lanes
        seconds_per_token=1./pool.model.token_rate(live,pool.servers)
        # A fixed 128-token design horizon never reads the response length being served.
        design_tokens=pool.model.context_limit//32
        scores.append((prefill*(1+waiting)+design_tokens*seconds_per_token,i))
    return min(scores)[1]


def main():
    seats=job_service()
    old=pd.read_parquet(OUT/"inference_requests.parquet").sort_values("request").reset_index(drop=True)
    new=simulate_day(seats,selector,output_prefix="r5_causal_inference").sort_values("request").reset_index(drop=True)
    keys=["request","arrival_s","context_tokens","output_tokens"]
    pd.testing.assert_frame_equal(old[keys],new[keys],check_exact=True)
    reference=float(old.context_tokens.median())
    lower=[]
    for hw in ("H100","B200"):
        model=ServiceEnvelope.read(hw)
        lower.append(model.prefill_seconds(old.context_tokens.to_numpy(),reference)
                     +(old.output_tokens.to_numpy()-1)*model.output_min_s)
    ideal=np.minimum.reduce(lower)
    for g in (old,new):
        if np.any(g.latency_s.to_numpy()<ideal-1e-7):
            raise ArithmeticError("Observed latency below the service model's relaxed bound")
    comp=[]
    for desc,g in (("issued_fixed_reservations",old),("arrival_aware_routing",new)):
        comp.append(dict(route=desc,requests=len(g),p99_s=g.latency_s.quantile(.99),
            p99_queue_s=(g.prefill_start_s-g.arrival_s).quantile(.99),
            lower_p99_s=float(np.quantile(ideal,.99)),gain_s=old.latency_s.quantile(.99)-g.latency_s.quantile(.99),
            p99_target_s=old.latency_s.quantile(.99)-10))
    pd.DataFrame(comp).to_csv(OUT/"r5_inference_latency_audit.csv",index=False)
    print(pd.DataFrame(comp).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        main()
