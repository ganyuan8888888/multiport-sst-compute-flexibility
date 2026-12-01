"""Choose a pre-fault rack mask for complete training gangs under a common rack budget.

A single mask must serve any failed port and either relay-severity endpoint.
The normal checkpoint ledger, pre-event schedule and device envelopes are the
only inputs to mask selection. The mid-severity event replay is run afterwards.
"""
import itertools
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal
from inputs import OUT
from rack_transfer import TransferEquipment, decide_fault, policy_set, rack_loads, prefault_resources
from task_recovery import PortRecovery

SLOTS = (48, 96, 144, 168, 216, 252)
METHODS = ("M1","M2","M3","M4ramp14")

def prospective_cost(slot, foundation, history):
    kw, activity, seats, day = foundation
    jobs, _, ledger = history
    now = slot * 300.
    device = TransferEquipment()
    bounds = np.zeros((3, 16))
    for port in range(3):
        interrupted = []
        for job in jobs:
            if job.port != port or job.stop_slot <= slot or job.start_slot >= slot + 6:
                continue
            saved, _ = ledger.at(job.index, now)
            pending = max(0., job.planned_work(now) - saved)
            # An interruption can invalidate all shards of a gang. The restart
            # and next planned interval are computed before knowing the outage.
            work_at_risk = job.planned_work(now + 1800.) - job.planned_work(now)
            occupancy = {server // 6 for server in seats[job.index]}
            interrupted.append((occupancy,job.start_slot*300.-now,pending,work_at_risk,job.servers))
        for severity in (.85, 1.4):
            _, idx, kept, routes = policy_set(device,port,kw[slot],*prefault_resources(day,slot),1.+activity[slot,port],severity,bank_kW=day.get("bank_power_kW",100.))
            for mask in range(16):
                route=routes[idx[mask]][0]
                exposure = 0.
                for racks,lead,rollback,future,servers in interrupted:
                    if all(kept[mask,r] or (route[r]>=0 and lead>=device.cold_restart_s) for r in racks):
                        continue
                    delay=max(device.cold_restart_s if route[r]>=0 else 300. for r in racks if not kept[mask,r])
                    exposure+=rollback+min(future,servers*max(0.,delay-max(lead,0.)))
                bounds[port,mask]=max(bounds[port,mask],exposure)
    return bounds

def select_mask(cost, budget):
    candidates=(v for v in itertools.product(range(16),repeat=3)
                if sum(bin(x).count("1") for x in v)==budget)
    def objective(v):
        score=cost[np.arange(3),v]
        return max(score),sum(score),max(bin(x).count("1") for x in v),v
    return min(candidates,key=objective)

def run():
    # All normal histories and all masks are fixed before replaying an outage.
    foundation={m:rack_loads(m) for m in METHODS}
    histories={m:normal(m,save=False) for m in METHODS}
    design="M4ramp14"
    masks={}
    for slot in SLOTS:
        individual=[prospective_cost(slot,foundation[m],histories[m]) for m in METHODS]
        bounds=np.max(individual,axis=0)
        for budget in (0,3,6,9,12):
            selected=select_mask(bounds,budget)
            masks[slot,budget]=selected
    rows=[]
    for budget in (9,6,3,0,12):
        for m in METHODS:
            for slot in SLOTS:
                fixed=masks[slot,budget]
                for port in range(3):
                    arm,route,circuit,_,_=decide_fault("M4" if m==design else m,slot,port,foundation[m],
                            override=fixed,arm_limit=budget)
                    engine=PortRecovery(m,port,slot,6,histories[m],wiring=(route,circuit,foundation[m][0]))
                    result,_=engine.run()
                    result.update(racks=budget,mask_A=arm[0],mask_B=arm[1],mask_C=arm[2],
                            failed_port_mask=arm[port])
                    rows.append(result)
            print(budget,m,sum(r["all_restored"] for r in rows if r["method"]==m and r["racks"]==budget),flush=True)
        pd.DataFrame(rows).to_csv(OUT/"gang_predecessor_equal_racks.csv",index=False)
    table=pd.DataFrame(rows)
    if len(table)!=360 or table.duplicated(["method","racks","fault_slot","failed_port"]).any():
        raise ArithmeticError("Incomplete matched-budget experiment")
    for _,group in table.groupby(["racks","fault_slot"]):
        if len(group[["mask_A","mask_B","mask_C"]].drop_duplicates())!=1:
            raise ArithmeticError("Standby placement changed after the outage")
    prev=pd.read_csv(OUT/"balanced_standby_all_methods.csv")
    out=table.groupby(["racks","method"]).agg(new_success=("all_restored","sum"),debt_server_s=("final_debt_server_s","mean"))
    out["rotation_success"]=prev.groupby(["racks","method"]).restored.sum()
    out.to_csv(OUT/"gang_predecessor_recovery_summary.csv")
def nine_rack_missions():
    from mission_domain_trials import fault_missions
    w=pd.read_csv(OUT/"gang_predecessor_equal_racks.csv").query("racks==9")
    masks={int(k):tuple(map(int,g.iloc[0])) for k,g in w.groupby("fault_slot")[["mask_A","mask_B","mask_C"]]}
    if len(masks)!=6 or any(sum(bin(x).count("1") for x in mask)!=9 for mask in masks.values()):
        raise ArithmeticError("Invalid prefault nine-rack placement")
    cases=fault_missions(METHODS,"matched_nine_rack_missions.csv",rack_masks=masks)
    keys=["method","fault_slot","failed_port"]
    matched=cases.merge(w,on=keys,validate="one_to_one",suffixes=("_event","_record"))
    for col in ("final_debt_server_s","last_durable_s","surviving_reserve_min_kWh","recovery_electricity_USD"):
        if len(matched)!=72 or not np.allclose(matched[col+"_event"],matched[col+"_record"],atol=1.e-7):
            raise ArithmeticError("Forward electrothermal mission differs from rack ledger: "+col)
    cases.to_csv(OUT/"matched_nine_rack_cases.csv",index=False)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--physical-nine",action="store_true");args=parser.parse_args()
    with threadpool_limits(1):
        if args.physical_nine:nine_rack_missions()
        else:run()
