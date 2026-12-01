"""Minimize late durable writes in the 18 issued events at fixed service targets."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from checkpoints import normal
from rack_transfer import rack_loads, decide_fault
from external_thermal_and_service import durable_evidence
from task_recovery import PortRecovery
from m4_checkpoint_policy import reservations, issued_reservations
from r3_recovery_validation import SLOTS, CASES, EVENT_SECONDS_TOL, WORK_TOL_SERVER_S


def run():
    tag=CASES["M4"]
    jobs,writes,ledger=history=normal(tag,save=False)
    foundation=rack_loads(tag)
    masks=pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4' and budget==9").set_index(["fault_slot","failed_port"])
    previous=pd.read_csv(OUT/"r3_physical_events.csv").set_index(["slot","failed_port"])
    rows=[]; limits=[]
    for slot in SLOTS:
        start=300*slot
        for port in range(3):
            row=masks.loc[(slot,port+1)]
            mask=tuple(int(row["mask_"+c]) for c in "ABC")
            _,route,wires,_,_=decide_fault("M4",slot,port,foundation,override=mask)
            for j in jobs:
                if j.port!=port:
                    continue
                target=ledger.at(j.index,start+1800)[0]
                if target<=ledger.at(j.index,start)[0]+WORK_TOL_SERVER_S:
                    continue
                # Even perfect checkpoints cannot release a job before arrival or
                # deliver its non-duplicated compute faster than its gang size.
                limits.append(dict(slot=slot,failed_port=port+1,job=j.index,release_s_from_fault=j.release*300-start,
                                   required_server_s=target,servers=j.servers,
                                   earliest_compute_s=max(0.,j.release*300-start+target/j.servers)))
            variants=(("issued",{}),("due_writes",reservations(history,slot,port)),
                      ("reserved_queue",issued_reservations(history,slot,port)))
            for name,weights in variants:
                sim=PortRecovery(tag,port,slot,6,history,wiring=(route,wires,foundation[0]),checkpoint_reservation=weights)
                result,_=sim.run()
                tasks,_,work,elapsed=durable_evidence(sim)
                complete=(work<=WORK_TOL_SERVER_S and result["interrupted_service_server_s"]<=WORK_TOL_SERVER_S)
                if abs(work-result["final_debt_server_s"])>WORK_TOL_SERVER_S or (complete and abs(elapsed-result["last_durable_s"])>EVENT_SECONDS_TOL):
                    raise ArithmeticError("Task receipts and event model differ")
                if name=="issued" and (not complete or abs(previous.loc[(slot,port+1),"event_s"]-elapsed)>EVENT_SECONDS_TOL):
                    raise ArithmeticError("Original event could not be reproduced")
                rows.append(dict(policy=name,slot=slot,failed_port=port+1,complete=complete,elapsed_s=elapsed if complete else np.nan,
                                 work_remaining=work,protected_at_fault_server_s=sim.initial_debt,targets=len(tasks),
                                 healthy_shortfall=result["healthy_due_shortfall_server_s"],inference_shortfall=result["interrupted_service_server_s"]))
    data=pd.DataFrame(rows)
    baseline=data.query("policy=='issued'").set_index(["slot","failed_port"])
    for _,g in data.groupby("policy"):
        aligned=g.set_index(["slot","failed_port"]).loc[baseline.index]
        if not np.allclose(aligned.protected_at_fault_server_s,baseline.protected_at_fault_server_s) or not aligned.targets.eq(baseline.targets).all():
            raise ArithmeticError("The policy changed a protected obligation")
    data.to_csv(OUT/"r3_event_deadline_trials.csv",index=False)
    pd.DataFrame(limits).to_csv(OUT/"r3_job_release_bounds.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
