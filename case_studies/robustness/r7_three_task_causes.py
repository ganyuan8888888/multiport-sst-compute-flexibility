"""Trace actual jobs omitted at a design endpoint, including unaffected-port deadlines."""
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from requalified_normal import CASES
from r7_three_rack_design import ledger,recourse,three_rack_plant
from r7_checkpoint_shares import build_policy,healthy_writes
from m4_checkpoint_policy import issued_reservations
from r6_zero_recovery import ReservedSeats
from task_recovery import PortRecovery


def run():
    with threadpool_limits(1):
        layout=pd.read_csv(OUT/"r7_three_rack_layout.csv").set_index("slot")
        deployed_file=OUT/"r7_checkpoint_deployed_rules.csv"
        rules=pd.read_csv(deployed_file if deployed_file.exists() else OUT/"r7_checkpoint_share_rules.csv")
        first=pd.read_csv(OUT/"r7_checkpoint_share_rules.csv").set_index(["slot","port"])
        tag=CASES["M4"];plant=three_rack_plant("M4");nominal=ledger(tag,1.);history=ledger(tag,.6)
        rows=[]
        for r in rules.itertuples():
            s,p=r.slot,r.port
            mask=tuple(int(layout.at[s,"mask_"+c]) for c in "ABC")
            wire=recourse("M4",plant,s,p,mask,{})
            for name in (("before","shares","deployed") if deployed_file.exists() else ("before","shares")):
                improved=name!="before"
                rule=first.loc[s,p] if name=="shares" else r
                policy=build_policy(healthy_writes(nominal,s,p),(rule.healthy_share,rule.restore_share,rule.commit_share,rule.order)) if improved else None
                if name=="deployed":
                    policy.allow_refresh=bool(r.allow_refresh)
                sim=PortRecovery(tag,p,s,6,history,controller="M4",link_scale=.60,
                     wiring=wire,operating_day=plant[-1],checkpoint_reservation=issued_reservations(nominal,s,p),
                     recovery_placement=ReservedSeats(rule.order if improved else "deadline"),bandwidth_policy=policy,resume_idle_prefix=True)
                outcome,_=sim.run()
                for job in sim.jobs:
                    due=min(sim.end,(job.stop_slot+job.slack)*300.)
                    opening=history[2].at(job.index,sim.start)[0]
                    if job.port==p:
                        task=sim.tasks.get(job.index)
                        if task is None:continue
                        target,final,work=task.target,task.saved,task.work
                        phase=task.phase;native=job.index in sim.native_jobs;read_GB=task.transferred/1e9
                        arrivals=[(round(t-sim.start,2),e) for t,j,e,_ in sim.events if j==job.index]
                    else:
                        if due<=sim.start:continue
                        target=history[2].at(job.index,due)[0]
                        if target<=opening+1e-7:continue
                        final=max([opening]+[v for t,v in sim.healthy_receipts.get(job.index,()) if t<=due+1e-8])
                        work=float('nan');phase="healthy";native=True;read_GB=0.
                        arrivals=[(round(t-sim.start,2),"durable") for t,_ in sim.healthy_receipts.get(job.index,())]
                    rows.append(dict(slot=s,failed_port=p+1,bandwidth=.6,policy=name,job=job.index,port=job.port+1,
                        release_slot=job.release,issued_start=job.start_slot,stop_slot=job.stop_slot,deadline_slot=due/300,
                        servers=job.servers,positions=','.join(map(str,sim.seating[job.index])),native=native,
                        target=target,initial=opening,final=final,uncertified_work=work,missing=max(0.,target-final),
                        phase=phase,payload_GB=job.payload()/1e9,read_GB=read_GB,events=repr(arrivals)))
                z=pd.DataFrame([a for a in rows if a["slot"]==s and a["policy"]==name])
                if abs((z.missing.sum()-outcome["final_debt_server_s"]-outcome["healthy_due_shortfall_server_s"]))>1e-6:
                    raise ArithmeticError("Job-accounted shortfall differs from physical event recovery")
        cols="slot failed_port bandwidth policy job port release_slot issued_start stop_slot deadline_slot servers positions native target initial final uncertified_work missing phase payload_GB read_GB events".split()
        frame=pd.DataFrame(rows,columns=cols)
        frame.to_csv(OUT/"r7_three_task_causes.csv",index=False)
        print(frame[frame.missing>1e-6].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
