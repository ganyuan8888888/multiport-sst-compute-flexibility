"""Lower bounds and deadline-aware checkpoint bandwidth on the fixed nine-rack fault experiment."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal
from fabric import DirectedTopology
from inputs import OUT
from m4_dispatch_refinement import POLICY
from m4_fault_recourse import masks_from, balance_after_trip
from m4_checkpoint_policy import last_writes, priority_plan
from rack_transfer import rack_loads, decide_fault
from standby_gang_predecessor import SLOTS
from task_recovery import PortRecovery


def lower_bound(writes, topology, slot):
    # For each required shard, give it exclusive use of every link before the
    # shared durable-store serializer. This relaxes physical contention but
    # retains store-and-forward causality, the real release time and all bytes.
    releases=[]
    for w in writes:
        for rack,size in w.shards:
            path=topology.route(f"rack-{w.port}-{rack}","durable-store",size)
            edges=[topology.links[name] for name in path]
            if edges[-1].sharing!="checkpoint-io":
                raise ArithmeticError("Target path bypasses the shared store")
            at=w.ready+sum(edge.delay+size/edge.rate for edge in edges[:-1])
            releases.append((at,size))
    if not releases:return 0.
    pending=0.;earliest=slot*300.
    for at,size in sorted(releases,reverse=True):
        pending+=size
        earliest=max(earliest,at+pending/topology.capacity["checkpoint-io"]+edges[-1].delay)
    return earliest-slot*300.


def experiment(bandwidths=(1.,.6,1.25)):
    ref=normal(POLICY,save=False)
    masks=masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")
    racks=rack_loads(POLICY)
    shares=(0.,.75,.875,.9375)
    plans={(s,p,k):priority_plan(ref,s,p,k) for s in SLOTS for p in range(3) for k in shares}
    cases=[]
    for s in SLOTS:
        for p in range(3):
            _,route,ride,_,_=decide_fault("M4",s,p,racks,override=masks[s])
            day=balance_after_trip(racks[3],racks[0],p,s,route,ride)
            cases.append((s,p,route,ride,day))
    out=[]
    for scale in bandwidths:
        fabric=DirectedTopology.cluster(uplink_gbps=200*scale,checkpoint_gbps=80*scale)
        hist=normal(POLICY,save=False,topology=fabric)
        for slot,port,route,ride,day in cases:
            bound=lower_bound(last_writes(hist,slot,port),fabric,slot)
            for share in shares:
                rec=PortRecovery(POLICY,port,slot,6,hist,link_scale=scale,wiring=(route,ride,racks[0]),
                    operating_day=day,checkpoint_reservation=plans[slot,port,share]).run()[0]
                if rec["native_jobs"]!=rec["affected_jobs"] or not rec["all_restored"]:
                    raise ArithmeticError("A replacement execution requires a different service bound")
                if rec["last_durable_s"]+1e-6<bound:raise ArithmeticError("Measured acknowledgement preceded the store bound")
                out.append(dict(rec,bandwidth=scale,quota=share,earliest_possible_s=bound))
        print("Shared store",scale,flush=True)
    df=pd.DataFrame(out)
    if df.duplicated(["bandwidth","quota","fault_slot","failed_port"]).any():raise ArithmeticError("Duplicate case")
    df.to_csv(OUT/"m4_checkpoint_store_trials.csv",index=False)
    summary=df.groupby(["bandwidth","quota"]).agg(mean_s=("last_durable_s","mean"),
            conditional_floor_s=("earliest_possible_s","mean"),healthy_shortfall=("healthy_due_shortfall_server_s","max"),
            max_s=("last_durable_s","max"),success=("all_restored","sum")).reset_index()
    summary.to_csv(OUT/"m4_checkpoint_store_summary.csv",index=False)
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):experiment()
