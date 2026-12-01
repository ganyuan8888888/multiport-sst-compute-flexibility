"""Retiming of released jobs on their original hardware against frozen durable-work promises."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from threadpoolctl import threadpool_limits
from checkpoints import normal
from dispatch import Rows, replay_day
from external_thermal_and_service import durable_evidence
from fabric import DirectedTopology
from inputs import OUT
from rack_transfer import rack_loads, decide_fault
from task_recovery import PortRecovery
from r3_recovery_validation import CASES, SLOTS, WORK_TOL_SERVER_S

TAG="M4R3DeadlineTiming"


def solve(history):
    jobs,writes,ledger=history
    serial=DirectedTopology.cluster().capacity["checkpoint-io"]
    inventory=defaultdict(list)
    for w in writes:
        inventory[w.job].append(w)
    requirements=[]
    for t in SLOTS:
        for j in jobs:
            q=ledger.at(j.index,(t+6)*300.)[0]
            if q>ledger.at(j.index,t*300.)[0]+1e-6:
                due=next(w for w in inventory[j.index] if w.work>=q-1e-6)
                requirements.append((t,j.index,due.ready-t*300.+j.payload()/serial))
    from r3_deadline_dispatch import TARGET
    eligible={jid for t,jid,latency in requirements if latency>TARGET*300}
    options={}; workload=defaultdict(list); starts=[]
    model=Rows()
    for j in jobs:
        first=j.release if j.index in eligible else j.start_slot
        opt=np.arange(first,j.start_slot+1)
        cols=np.arange(len(starts),len(starts)+len(opt))
        options[j.index]=(cols,opt)
        model.add(cols,np.ones(len(opt)),1.,1.)
        for col,s in zip(cols,opt):
            starts.append(int(s))
            for tick in range(s,s+j.duration):
                workload[tick,j.port].append((col,j.servers))
    inference=np.load(OUT/"day_input.npz")["inference"]
    for (tick,port),items in workload.items():
        cols,vals=zip(*items)
        model.add(cols,vals,-np.inf,24-int(inference[tick,port]))
    n=len(starts)
    deadline={(t,p):n+i for i,(t,p) in enumerate((t,p) for t in SLOTS for p in range(3))}
    worst=n+len(deadline)
    for t,jid,time in requirements:
        j=jobs[jid]; cols,opt=options[jid]
        delay=np.maximum(0.,time+300.*(opt-j.start_slot))
        model.add([*cols,deadline[t,j.port]],[*delay,-1.],-np.inf,0.)
    for col in deadline.values():
        model.add([col,worst],[1.,-1.],-np.inf,0.)
    bounds=Bounds(np.zeros(worst+1),np.r_[np.ones(n),np.full(worst-n+1,np.inf)])
    integer=np.r_[np.ones(n),np.zeros(worst-n+1)]
    def optimize(cost):
        res=milp(cost,integrality=integer,bounds=bounds,constraints=LinearConstraint(model.mat(worst+1),model.l,model.h),
                 options={"mip_rel_gap":1.e-9})
        if not res.success:
            raise RuntimeError(res.message)
        return res
    c=np.zeros(worst+1);c[worst]=1
    optimum=optimize(c)
    model.add([worst],[1.],-np.inf,optimum.fun+1.e-6)
    c[:]=0;c[n:worst]=1.
    for j in jobs:
        cols,opt=options[j.index]
        c[cols]=.001*(j.start_slot-opt)
    sol=optimize(c)
    proposal=[]
    for j in jobs:
        cols,opt=options[j.index]
        s=int(opt[np.argmax(sol.x[cols])])
        if not j.release<=s<=j.start_slot:
            raise ArithmeticError("Unreleased or delayed job")
        proposal.append((j.index,j.port,s))
    return np.asarray(proposal),optimum.fun


class FixedPromises:
    def __init__(self,old,new,trip):
        self.old,self.new,self.trip=old,new,trip

    def at(self,job,time):
        return (self.new if time<=self.trip else self.old).at(job,time)


def replay_timing(plan,approx,original,tag=TAG,stem="r3_retimed"):
    base=CASES["M4"]
    src=np.load(OUT/f"day_{base}.npz")
    np.savez_compressed(OUT/f"assign_{tag}.npz",plan=plan)
    day=replay_day("M4",plan,(src["battery"],src["energy"]),fixed_reactive=src["q"],destination=OUT/f"day_{tag}.npz")
    if (day["seats"].max()>24 or abs(day["saved"].sum()-src["saved"].sum())>1e-8 or
            not np.array_equal(day["battery"],src["battery"]) or not np.array_equal(day["energy"],src["energy"])):
        raise ArithmeticError("Retiming changed installed resources or total service")
    new=normal(tag,save=False)
    foundation=rack_loads(tag)
    source=pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4' and budget==9").set_index(["fault_slot","failed_port"])
    rows=[];jobs=[]
    changed=sum(j.start_slot!=k.start_slot for j,k in zip(original[0],new[0]))
    for t in SLOTS:
        start=t*300.
        preledger=FixedPromises(original[2],new[2],start)
        for port in range(3):
            row=source.loc[t,port+1];mask=tuple(int(row["mask_"+c]) for c in "ABC")
            _,route,wire,_,_=decide_fault("M4",t,port,foundation,override=mask)
            sim=PortRecovery(tag,port,t,6,(new[0],new[1],preledger),wiring=(route,wire,foundation[0]),checkpoint_reservation={})
            result,_=sim.run()
            evidence,_,debt,duration=durable_evidence(sim)
            by_job={i:(saved,when) for i,target,initial,saved,when in evidence}
            full_shortfall=healthy_debt=0.
            for j in original[0]:
                if j.port!=port:
                    due=min(start+1800.,(j.stop_slot+j.slack)*300.)
                    if due>start:
                        target=original[2].at(j.index,due)[0]
                        pre=new[2].at(j.index,start)[0]
                        saved=max([pre]+[v for when,v in sim.healthy_receipts.get(j.index,()) if when<=due+1.e-8])
                        healthy_debt+=max(0.,target-saved)
                    continue
                target=original[2].at(j.index,start+1800.)[0]
                if not target:
                    continue
                pre=new[2].at(j.index,start)[0]
                saved,when=by_job.get(j.index,(pre,0.))
                full_shortfall+=max(0.,target-saved)
                jobs.append((t,port+1,j.index,target,pre,saved,when))
            if abs(debt-full_shortfall)>WORK_TOL_SERVER_S:
                raise ArithmeticError("A protected job was omitted")
            rows.append(dict(slot=t,failed_port=port+1,changed_starts=changed,forecast_worst_s=approx,
                             elapsed_s=duration if result["all_restored"] else np.nan,
                             complete=result["all_restored"],debt=debt,healthy_shortfall=result["healthy_due_shortfall_server_s"],
                             healthy_original_debt=healthy_debt,
                             inference_shortfall=result["interrupted_service_server_s"],min_grid_voltage=np.min(day["v"]),
                             max_grid_voltage=np.max(day["v"]),min_decay=np.min(day["alpha"]),max_Tj=np.max(day["Tj"])))
    pd.DataFrame(rows).to_csv(OUT/f"{stem}_events.csv",index=False)
    pd.DataFrame(jobs,columns="slot failed_port job original_target_server_s initial_server_s final_server_s completion_s".split()).to_csv(OUT/f"{stem}_promises.csv",index=False)


def run():
    original=normal(CASES["M4"],save=False)
    replay_timing(*solve(original),original)
    native_write_bounds(original)


def native_write_bounds(original):
    new=normal(TAG,save=False);network=DirectedTopology.cluster()
    writes=defaultdict(list)
    for w in new[1]:
        writes[w.job].append(w)
    supply=rack_loads(TAG)
    masks=pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4' and budget==9").set_index(["fault_slot","failed_port"])
    receipts=pd.read_csv(OUT/"r3_retimed_promises.csv").set_index(["slot","failed_port","job"])
    rows=[]
    for t in SLOTS:
        clock=300.*t
        for p in range(3):
            mask=tuple(int(masks.loc[(t,p+1),"mask_"+c]) for c in "ABC")
            _,_,wires,_,_=decide_fault("M4",t,p,supply,override=mask)
            for j in new[0]:
                if j.port!=p or not all(wires[k//6] and wires[k//6].eligible and wires[k//6].retained for k in supply[2][j.index]):
                    continue
                target=original[2].at(j.index,clock+1800.)[0]
                if target<=new[2].at(j.index,clock)[0]+WORK_TOL_SERVER_S:
                    continue
                write=next(w for w in writes[j.index] if w.work>=target-WORK_TOL_SERVER_S)
                ready=j.release*300.-clock+write.ready-j.start_slot*300.
                path_times=[]
                for rack,size in write.shards:
                    route=network.route(f"rack-{p}-{rack}","durable-store",size)
                    path_times.append(sum(size/network.links[e].rate+network.links[e].delay for e in route))
                payload=sum(size for _,size in write.shards)
                transfer=max(max(path_times),payload/network.capacity["checkpoint-io"])
                actual=receipts.loc[(t,p+1,j.index),"completion_s"]
                if actual+1e-5<ready+transfer:
                    raise ArithmeticError("Durable receipt precedes a mandatory computation or transmission")
                rows.append(dict(slot=t,failed_port=p+1,job=j.index,shards=len(write.shards),payload_bytes=payload,
                                 earliest_ready_s=ready,earliest_transfer_s=transfer,earliest_ack_s=ready+transfer,observed_ack_s=actual))
    pd.DataFrame(rows).to_csv(OUT/"r3_native_write_bounds.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
