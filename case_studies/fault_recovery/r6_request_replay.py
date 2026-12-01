"""Replay each of the 18 contingencies for the same schedule used by the R5 meter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from inputs import OUT
from r5_routed_dispatch import TAGS
from r6_policy_decisions import evaluate,measure_fixed_preparation


def matched_pair(item):
    return measure_fixed_preparation(*item)


def matched(tags,prefix):
    with ProcessPoolExecutor(max_workers=min(2,len(tags))) as executor:
        cases=pd.DataFrame([row for rows in executor.map(matched_pair,tags.items()) for row in rows])
    keys=["method","common_active_racks","fault_slot","failed_port"]
    if cases.duplicated(keys).any() or len(cases)!=36*len(tags):
        raise ArithmeticError("Unpaired common-preparation trial")
    cases["observed_s"]=np.where(cases.all_restored,cases.last_durable_s,1800.)
    cases.to_csv(OUT/f"{prefix}_matched_cases.csv",index=False)
    table=cases.groupby(keys[:2]).agg(events=("all_restored","size"),complete=("all_restored","sum"),
        owed=("initial_debt_server_s","sum"),unfinished=("final_debt_server_s","sum"),delay_s=("observed_s","mean")).reset_index()
    table["recovery_pct"]=100*(1-table.unfinished/table.owed)
    table.to_csv(OUT/f"{prefix}_matched.csv",index=False)


def entries(tag):
    return dict(TAGS,M4=tag)


def run_case(item):
    method,tag,prefix=item
    evaluate(method,tag,prefix)


def collect(prefix,tags):
    outputs={}
    for kind in ("cases","missions","decisions"):
        groups=[]
        for m,tag in tags.items():
            z=pd.read_csv(OUT/f"{prefix}_{m}_{kind}.csv",float_precision="round_trip")
            if kind!="missions" and not z.schedule.eq(tag).all():
                raise ArithmeticError("R6 case and R5 schedule differ")
            groups.append(z.assign(method=m,schedule=tag))
        data=pd.concat(groups,ignore_index=True)
        count=18*len(tags)*(120 if kind=="missions" else 1)
        keys=["method","slot","port","sec"] if kind=="missions" else ["method","fault_slot","failed_port"]
        if len(data)!=count or data.duplicated(keys).any():
            raise ArithmeticError("Incomplete or duplicated fault trajectory")
        data.to_csv(OUT/f"{prefix}_{kind}.csv",index=False)
        outputs[kind]=data
    rows=[]
    for method,tag in tags.items():
        z=outputs["cases"].query("method==@method")
        trace=outputs["missions"].query("method==@method")
        temps=trace[["T_P","T_A","T_B","T_C"]]
        i,j=np.unravel_index(np.argmax(temps.to_numpy()),temps.shape)
        hottest=trace.iloc[i]
        healthy=max(trace.loc[trace.port!=p,"util_"+c].abs().max() for p,c in enumerate("ABC",1))
        reserve=min(trace.loc[trace.port!=p,"energy_"+c].min() for p,c in enumerate("ABC",1))
        rows.append(dict(method=method,schedule=tag,events=len(z),complete=int(z.all_restored.sum()),
            metric_1=np.where(z.all_restored,z.last_durable_s,1800.).mean(),
            metric_2=100*(1-z.final_debt_server_s.sum()/z.initial_debt_server_s.sum()),
            metric_3=z.final_debt_server_s.mean(),metric_4=z.rollback_at_fault_server_s.mean(),
            metric_5=z.restored_payload_GB.mean(),metric_6=healthy*100,metric_7=trace.decay_s.min(),
            metric_8=temps.to_numpy().max(),metric_9=reserve,metric_10=z.recovery_electricity_USD.mean(),
            hottest_slot=hottest.slot,hottest_failure=hottest.port,hottest_sec=hottest.sec,hottest_bridge=temps.columns[j]))
    view=pd.DataFrame(rows);view.to_csv(OUT/f"{prefix}_metrics.csv",index=False)
    print(view.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--m4",default=TAGS["M4"])
    p.add_argument("--prefix",default="r6_request")
    p.add_argument("--m4-only",action="store_true");p.add_argument("--controls-only",action="store_true")
    p.add_argument("--native",action="store_true");p.add_argument("--matched-only",action="store_true")
    opt=p.parse_args()
    if opt.m4_only and opt.controls_only:p.error("Choose one subset")
    from r5_native_request_controls import NATIVE
    choices=dict(NATIVE,M4=opt.m4) if opt.native else entries(opt.m4)
    if opt.m4_only:choices={"M4":opt.m4}
    if opt.controls_only:choices={m:t for m,t in choices.items() if m!="M4"}
    if opt.matched_only:
        matched(choices,opt.prefix)
        raise SystemExit(0)
    tasks=[(m,t,opt.prefix) for m,t in choices.items()]
    if len(tasks)==1:run_case(tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=min(2,len(tasks))) as pool:list(pool.map(run_case,tasks))
    collect(opt.prefix,choices)
