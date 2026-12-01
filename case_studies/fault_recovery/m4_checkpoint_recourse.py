"""Test priority of M4's final durable checkpoints at the original link capacities."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal
from fabric import DirectedTopology
from rack_transfer import rack_loads,decide_fault
from task_recovery import PortRecovery
from inputs import OUT
from m4_fault_recourse import balance_after_trip,masks_from,reservations
from m4_dispatch_refinement import POLICY
from standby_gang_predecessor import SLOTS


def run():
    foundation=rack_loads(POLICY)
    choices={"native":masks_from(pd.read_csv(OUT/"r19d_m4_prefault_masks.csv")),
             "matched":masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")}
    reference=normal(POLICY,save=False)
    registered={(s,p):reservations(reference,s,p) for s in SLOTS for p in range(3)}
    results=[]
    for bandwidth in (1.,.60,1.25):
        history=normal(POLICY,save=False,topology=DirectedTopology.cluster(
            uplink_gbps=200*bandwidth,checkpoint_gbps=80*bandwidth))
        commits=pd.DataFrame(history[2].log)
        for slot in SLOTS:
            for p in range(3):
                q=commits[(commits.port==p)&(commits.committed_s>slot*300)&(commits.committed_s<=(slot+6)*300)]
                last_ready=q.sort_values("committed_s").groupby("job").tail(1).ready_s.max()-slot*300
                for mode,masks in choices.items():
                    arm,route,ride,_,_=decide_fault("M4",slot,p,foundation,override=masks[slot])
                    physical=balance_after_trip(foundation[3],foundation[0],p,slot,route,ride)
                    for flag in (False,True):
                        engine=PortRecovery(POLICY,p,slot,6,history,link_scale=bandwidth,
                            wiring=(route,ride,foundation[0]),operating_day=physical,
                            checkpoint_reservation=registered[slot,p] if flag else None)
                        event=engine.run()[0]
                        results.append(dict(event,bandwidth=bandwidth,mode=mode,priority=flag,last_ready_s=last_ready))
        print("Replayed",bandwidth,flush=True)
    table=pd.DataFrame(results)
    if len(table)!=216 or table.duplicated(["mode","bandwidth","fault_slot","failed_port","priority"]).any():
        raise ArithmeticError("Incomplete paired checkpoint evidence")
    table.to_csv(OUT/"m4_checkpoint_trials.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):run()
