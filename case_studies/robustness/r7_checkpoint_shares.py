"""Reserve physical checkpoint bandwidth for work due on surviving and isolated ports.

Search only the already identified endpoint counterexamples. Every candidate
uses the same three rack positions, bytes, link capacities, jobs and due times.
The selection reads regular development grids, independently of the fault cohorts.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from requalified_normal import CASES
from m4_checkpoint_policy import issued_reservations
from r7_three_rack_design import ledger, recourse, service, three_rack_plant

# Extra queue shares are divided over the physical shards of a distributed write.
# (healthy checkpoint, migrated restore, migrated commit, seat order).
CANDIDATES=(
    (0,0,0,"deadline"),(3,0,0,"deadline"),(15,0,0,"deadline"),
    (3,0,3,"deadline"),(15,0,3,"deadline"),(3,3,3,"deadline"),
    (15,3,3,"deadline"),(3,3,15,"deadline"),(0,0,3,"deadline"),
    (0,3,3,"deadline"),(0,3,15,"deadline"),(0,15,15,"deadline"),
    (3,0,3,"short"),(3,3,3,"short"),(0,3,15,"short"),(3,3,15,"work"),
)
COARSE=(.60,.80,1.,1.25)
FINE=tuple(round(.60+.05*i,2) for i in range(14))
NEW_HOLDOUT_SEED=727811
RULE_COLS="slot port rule healthy_share restore_share commit_share order levels failures worst_debt_server_s total_debt_server_s before_failures offline_worker_s".split()
SERVICE_COLS="debt_server_s inference_shortfall healthy_shortfall deficit success duration_s migrated_GB native affected".split()


@dataclass
class CheckpointShares:
    healthy:dict
    restore:float
    commit:float
    allow_refresh:bool=False

    def transfer_weight(self,reading,shards):
        return 1.+(self.restore if reading else self.commit)/shards

    def refresh_profitable(self,stage,task):
        if not self.allow_refresh or not task.seats:
            return False
        running=task.work if task.phase=="running" else task.claimed_checkpoint
        saved_seconds=(task.saved-running)/task.job.servers
        if saved_seconds<=0.:
            return False
        network=stage.fabric.topology
        load={}
        for seat in task.seats:
            rack=(stage.failed,(seat-24)//6) if seat>=24 else (task.port,seat//6)
            load[rack]=load.get(rack,0)+1
        longest=0.
        for (port,rack),count in load.items():
            size=task.payload_bytes*count/len(task.seats)
            path=network.route("durable-store",f"rack-{port}-{rack}",size)
            if not path:return False
            longest=max(longest,sum(size/network.links[e].rate+network.links[e].delay for e in path))
        read_time=max(longest,task.payload_bytes/network.capacity["checkpoint-io"])
        return saved_seconds>read_time+5.


def healthy_writes(nominal,slot,failed):
    jobs,writes,receipts=nominal
    start=slot*300.;end=start+1800.
    target={}
    for j in jobs:
        if j.port==failed:continue
        due=min(end,(j.stop_slot+j.slack)*300.)
        if due<=start:continue
        promised=receipts.at(j.index,due)[0]
        if promised>receipts.at(j.index,start)[0]+1e-7:
            target[j.index]=promised
    selected={}
    for w in writes:
        if w.job in target and w.work>=target[w.job]-1e-7:
            selected[w.job,w.checkpoint]=len(w.shards)
            del target[w.job]
    if target:raise ArithmeticError("A healthy job's promised checkpoint was not found")
    return selected


def build_policy(shards,params):
    healthy,restore,commit,_=params
    return CheckpointShares({key:1.+healthy/n for key,n in shards.items()},float(restore),float(commit))


def deficient_branches(layout,branches):
    failures=[]
    for slot,row in layout.iterrows():
        for port,suffix in enumerate("ABC"):
            tests=branches[(branches.slot==slot)&(branches.port==port)&(branches["mask"]==row["mask_"+suffix])&
                           (branches["mode"]==row["mode_"+suffix])]
            if len(tests)!=2:raise ArithmeticError("Both originally prescribed bandwidth endpoints are required")
            if not tests.success.all():failures.append((int(slot),port,tuple(int(row["mask_"+s]) for s in "ABC")))
    return failures


def develop(case):
    slot,port,mask=case
    with threadpool_limits(1):
        tic=perf_counter();plant=three_rack_plant("M4")
        nominal=ledger(CASES["M4"],1.)
        original=issued_reservations(nominal,slot,port)
        targets=healthy_writes(nominal,slot,port)
        wire=recourse("M4",plant,slot,port,mask,{})
        histories={b:ledger(CASES["M4"],b) for b in FINE}
        results={}
        def evaluate(rule_index,levels):
            params=CANDIDATES[rule_index];policy=build_policy(targets,params)
            for bw in levels:
                key=rule_index,bw
                if key not in results:
                    r=service("M4",plant,slot,port,bw,histories[bw],wire,original,
                              bandwidth_policy=policy,order=params[-1])
                    results[key]=dict(slot=slot,port=port,rule=rule_index,bandwidth=bw,
                                      healthy_share=params[0],restore_share=params[1],commit_share=params[2],
                                      order=params[3],**r)
            v=[results[rule_index,b] for b in levels]
            return (sum(not r["success"] for r in v),max(r["deficit"] for r in v),
                    sum(r["deficit"] for r in v),max(r["duration_s"] for r in v),rule_index)
        coarse=sorted(range(len(CANDIDATES)),key=lambda j:evaluate(j,COARSE))
        # Retain all candidates tied on the three primary physical criteria.
        leading=evaluate(coarse[0],COARSE)[:3]
        full=[j for j in coarse if evaluate(j,COARSE)[:3]==leading]
        full=sorted(set([0,*full,*coarse[:3]]))
        choice=min(full,key=lambda j:evaluate(j,FINE))
        red,worst,total,_,_=evaluate(choice,FINE);h,r,c,order=CANDIDATES[choice]
        selected=dict(slot=slot,port=port,rule=choice,healthy_share=h,restore_share=r,commit_share=c,order=order,
                      levels=len(FINE),failures=red,worst_debt_server_s=worst,total_debt_server_s=total,
                      before_failures=evaluate(0,FINE)[0],offline_worker_s=perf_counter()-tic)
        print("Development grid",selected,flush=True)
        return selected,list(results.values())


def run():
    layout=pd.read_csv(OUT/"r7_three_rack_layout.csv").set_index("slot")
    branches=pd.read_csv(OUT/"r7_three_rack_branches.csv")
    cases=deficient_branches(layout,branches)
    start=perf_counter()
    output=[]
    if cases:
        with ProcessPoolExecutor(max_workers=min(4,len(cases))) as pool:
            output=list(pool.map(develop,cases))
    chosen=pd.DataFrame([s for s,_ in output],columns=RULE_COLS)
    trials=pd.DataFrame([a for _,v in output for a in v],
                        columns=["slot","port","rule","bandwidth","healthy_share","restore_share","commit_share","order",*SERVICE_COLS])
    if trials.duplicated(["slot","port","rule","bandwidth"]).any():raise ArithmeticError("Duplicate development scenario")
    chosen["offline_wall_s"]=perf_counter()-start
    trials.to_csv(OUT/"r7_checkpoint_share_trials.csv",index=False)
    chosen.to_csv(OUT/"r7_checkpoint_share_rules.csv",index=False)


if __name__=="__main__":
    run()
