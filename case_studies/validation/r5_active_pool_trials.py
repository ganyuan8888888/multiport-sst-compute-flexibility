"""Check whether a smaller active inference pool can keep tail service on the same reservations."""
import numpy as np
import pandas as pd
from inputs import OUT
from dispatch import base
from inference_service import simulate_day
from r5_service_evidence import selector
from r5_request_load import busy_fraction


def sized_case(policy="lighter_class"):
    table=pd.read_csv(OUT/"r5_active_pool_trials.csv")
    row=table.loc[table.policy.eq(policy)].iloc[0]
    with np.load(OUT/f"r5_active_{policy}_duty.npz") as d:
        active=d["active"];reserved=d["reserved"];duty=d["effective_duty"]
    if (np.any(active>reserved) or np.any(active<0) or
            not np.array_equal(active[:24],reserved[:24]) or row.requests!=303792):
        raise ArithmeticError("Active-pool service exceeds the existing reservations")
    return duty,float(row.P99_s),np.divide(active,reserved,out=np.zeros_like(duty),where=reserved>0)


def run(policies=("lighter_class","one_active")):
    _,ctx,_,increment=base()
    reserved=ctx["inference"].copy()
    old=pd.read_parquet(OUT/"r5_causal_inference_requests.parquet").sort_values("request").reset_index(drop=True)
    prior=busy_fraction(old)
    # The workload announces its conversational or code-serving class at each hour.
    # Observe one full pair before right-sizing the lower-throughput class. At least
    # one active replica per available port leaves the request router its native choices.
    warm=old[old.arrival_s<7200.]
    throughput=[warm.loc[(warm.arrival_s//3600).eq(h),"output_tokens"].sum()/3600. for h in (0,1)]
    light=int(np.argmin(throughput))
    output=OUT/"r5_active_pool_trials.csv"
    archived=pd.read_csv(output) if output.exists() else pd.DataFrame()
    rows=[]
    for policy in policies:
        active=reserved.copy()
        use=np.arange(len(active))>=24
        lighter=(np.arange(len(active))//12%2)==light
        if policy=="lighter_class":use&=lighter
        cap=np.where(lighter,1,2) if policy=="two_heavy" else np.ones(len(active),dtype=int)
        active[use]=np.minimum(active[use],cap[use,None])
        prefix="r5_active_"+policy
        result=simulate_day(active,selector,output_prefix=prefix).sort_values("request").reset_index(drop=True)
        keys=["request","arrival_s","context_tokens","output_tokens"]
        pd.testing.assert_frame_equal(old[keys],result[keys],check_exact=True)
        fraction=busy_fraction(result)
        gpu_seconds=300.*8.*(fraction*active).sum(0)
        measured=pd.read_csv(OUT/(prefix+"_occupancy.csv")).set_index("port")
        if not np.allclose(gpu_seconds,measured.billed_gpu_s,atol=1.e-4,rtol=0):
            raise ArithmeticError("Capacity controller duty does not match executed service")
        effective=fraction*active/reserved
        np.savez_compressed(OUT/(prefix+"_duty.npz"),reserved=reserved,active=active,effective_duty=effective)
        gain=.86*(prior*reserved-fraction*active)*increment
        row=dict(policy=policy,requests=len(result),P99_s=result.latency_s.quantile(.99),
                 P99_change_s=result.latency_s.quantile(.99)-old.latency_s.quantile(.99),
                 accelerator_kWh_saved=gain.sum()/12,
                 direct_tariff_USD_saved=np.dot(gain.sum(1),ctx["price"])/12000)
        rows.append(row)
        updated=pd.DataFrame(rows)
        prior_rows=archived.loc[~archived.policy.isin(updated.policy)] if not archived.empty else archived
        pd.concat([prior_rows,updated],ignore_index=True).to_csv(output,index=False)
        print(row,flush=True)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument("--policies",nargs="+",choices=("lighter_class","one_active","two_heavy"),default=("lighter_class","one_active"))
    run(cli.parse_args().policies)
