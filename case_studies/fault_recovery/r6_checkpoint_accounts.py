"""Like-for-like physical recovery-time accounting on the issued M2 and M4 plans."""
import hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from checkpoints import normal
from fabric import DirectedTopology
from m4_checkpoint_policy import last_writes
from m4_checkpoint_service import lower_bound
from m4_dispatch_refinement import POLICY
from m4_fault_recourse import masks_from
from rack_transfer import rack_loads,decide_fault
from task_recovery import PortRecovery


def run(m4_tag=POLICY,m4_case_file="m4_coupled_fault_cases.csv",*,fixed_positions=False):
    controls=OUT/("r6_fixed_positions_cases.csv" if fixed_positions else "requalified_fault_cases.csv")
    prefix="r6_fixed_checkpoint" if fixed_positions else "r6_m2_m4_checkpoint"
    files=[controls,OUT/"assign_M2.npz",OUT/"day_M2.npz"]
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen=pd.read_csv(controls,float_precision="round_trip").query("method=='M2'")
    new=pd.read_csv(OUT/m4_case_file,float_precision="round_trip")
    if fixed_positions:
        new=new[new.method=="M4"]
    fabric=DirectedTopology.cluster()
    if fixed_positions:
        from r6_rack_positions import fixed_mask
        fixed={s:fixed_mask(9) for s in frozen.fault_slot.unique()}
    else:
        fixed=masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")
    rows=[];details=[]
    for name,tag,reference in (("M2","M2",frozen),("M4",m4_tag,new)):
        hist=normal(tag,save=False,topology=fabric)
        by_id={job.index:job for job in hist[0]}
        if name=="M2":foundation=rack_loads(tag)
        for event in reference.itertuples():
            slot,port=event.fault_slot,event.failed_port-1;start=slot*300.
            if event.armed_racks!=9:
                raise ArithmeticError("Equal-site comparison requires nine standby racks")
            all_native=bool(event.all_restored and event.native_jobs==event.affected_jobs)
            if name=="M2":
                _,route,held,_,_=decide_fault("M2",slot,port,foundation,override=fixed[slot])
                replay=PortRecovery("M2",port,slot,6,hist,wiring=(route,held,foundation[0])).run()[0]
                for field in ("last_durable_s","initial_debt_server_s","rollback_at_fault_server_s","final_debt_server_s","restored_payload_GB","all_restored"):
                    if abs(float(replay[field])-float(getattr(event,field)))>1e-7:
                        raise ArithmeticError("M2 replay drifted: "+field)
            writes=last_writes(hist,slot,port)
            if len(writes)!=event.affected_jobs:raise ArithmeticError("Target job list differs from the event ledger")
            requests=0.;bytes_total=0.;latest=0.
            for w in writes:
                prior=hist[2].at(w.job,start)[0];target=hist[2].at(w.job,start+1800.)[0]
                size=sum(volume for rack,volume in w.shards)
                details.append(dict(method=name,fault_slot=slot,failed_port=port+1,job=w.job,
                    start_slot=by_id[w.job].start_slot,checkpoint=w.checkpoint,ready_after_fault_s=w.ready-start,
                    servers=by_id[w.job].servers,target_server_s=target,already_durable_server_s=prior,
                    remaining_server_s=target-prior,checkpoint_bytes=size,shards=len(w.shards)))
                requests+=target-prior;bytes_total+=size;latest=max(latest,w.ready-start)
            lower=lower_bound(writes,fabric,slot) if all_native else np.nan
            elapsed=float(event.last_durable_s if event.all_restored else 1800.)
            if all_native and lower>elapsed+1e-7:raise ArithmeticError("Lower bound exceeds the observed acknowledgement")
            rows.append(dict(method=name,fault_slot=slot,failed_port=port+1,armed_racks=event.armed_racks,
                affected_jobs=len(writes),mandatory_server_s=requests,checkpoint_GB=bytes_total/1e9,
                last_data_ready_s=latest,store_payload_GB_s=fabric.capacity["checkpoint-io"]/1e9,
                native_jobs=event.native_jobs,all_restored=event.all_restored,lower_applicable=all_native,
                conditional_lower_s=lower,observed_s=elapsed,last_durable_s=event.last_durable_s,above_lower_s=elapsed-lower))
    cases=pd.DataFrame(rows)
    if cases.duplicated(["method","fault_slot","failed_port"]).any() or len(cases)!=36:raise ArithmeticError("Incomplete pairing")
    keys=["fault_slot","failed_port"];pair=cases.pivot(index=keys,columns="method",values="affected_jobs")
    both=pair.index[pair.min(axis=1)>0]
    common=pd.MultiIndex.from_frame(cases[keys]).isin(both)
    summaries=[]
    for group,condition in (("all_18",np.ones(len(cases),bool)),("both_have_due_jobs",common),("either_has_no_due_job",~common)):
        for name,g in cases.loc[condition].groupby("method"):
            summaries.append(dict(population=group,method=name,cases=len(g),mean_affected_jobs=g.affected_jobs.mean(),
                target_server_s=g.mandatory_server_s.mean(),target_checkpoint_GB=g.checkpoint_GB.mean(),
                lower_cases=int(g.lower_applicable.sum()),mean_last_ready_s=g.last_data_ready_s.mean(),mean_lower_s=g.conditional_lower_s.mean(),
                mean_observed_s=g.observed_s.mean(),mean_above_lower_s=g.above_lower_s.mean()))
    for file,expected in hashes.items():
        if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:raise ArithmeticError("Changed a frozen control file")
    cases.to_csv(OUT/f"{prefix}_cases.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/f"{prefix}_jobs.csv",index=False)
    overview=pd.DataFrame(summaries)
    overview.to_csv(OUT/f"{prefix}_summary.csv",index=False)
    print(overview.to_string(index=False),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--policy",default=POLICY);parser.add_argument("--cases",default="m4_coupled_fault_cases.csv")
    args=parser.parse_args()
    with threadpool_limits(1):run(args.policy,args.cases)
