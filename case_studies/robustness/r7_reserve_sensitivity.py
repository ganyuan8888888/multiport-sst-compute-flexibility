"""Hold the original 32 disturbances fixed and replay the five common reserve budgets."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from r7_paired_days import METHODS,DatedExperiment
from r7_paired_faults import SLOTS,setup,draw_params
from requalified_normal import CASES
from rack_transfer import decide_fault,TransferEquipment,local_trajectory
from checkpoints import normal
from fabric import DirectedTopology
from task_recovery import PortRecovery

BUDGETS=(0,3,6,9,12)


def replay_method(m, preventive=False):
    with threadpool_limits(1):
        plants,_=setup(DatedExperiment());plant=plants[m]
        tag=CASES[m];equip=TransferEquipment()
        if preventive:
            from m4_checkpoint_policy import issued_reservations
            from m4_fault_recourse import balance_after_trip
            from r6_zero_recovery import ReservedSeats
            nominal=normal(tag,save=False)
            reservations={(s,p):issued_reservations(nominal,s,p) for s in SLOTS for p in range(3)}
        operating={}
        masks=pd.read_csv(OUT/"issued_budget_cases.csv")
        distinct=masks[masks.budget.isin(BUDGETS)][["budget","fault_slot","mask_A","mask_B","mask_C"]].drop_duplicates()
        if len(distinct)!=len(BUDGETS)*len(SLOTS) or distinct.duplicated(["budget","fault_slot"]).any():
            raise ArithmeticError("A reserve layout depends on the method or on a future outage")
        circuits={};decisions={};records=[]
        for row in distinct.itertuples():
            mask=(row.mask_A,row.mask_B,row.mask_C)
            if sum(bin(int(s)).count("1") for s in mask)!=row.budget:raise ArithmeticError("Incorrect armed reserve")
            for port in range(3):
                for r,kw in enumerate(plant[0][row.fault_slot,port]):
                    key=equip,port,float(kw),(mask[port]>>r)&1,1.15
                    if key not in circuits:circuits[key]=local_trajectory(*key)[0]
                arm,route,survival,_,_=decide_fault(m,row.fault_slot,port,plant,override=mask,ride_lookup=circuits)
                decisions[row.budget,row.fault_slot,port]=(arm,route,survival)
                if preventive:
                    ordinary=dict(plant[-1],recovery_energy_floor=28.)
                    operating[row.budget,row.fault_slot,port]=balance_after_trip(ordinary,plant[0],port,row.fault_slot,route,survival)
        draws=qmc.Sobol(8,scramble=True,seed=14323).random_base2(5)
        for sample,x in enumerate(draws):
            slot,port,_,_,bw=draw_params(x)
            topology=DirectedTopology.cluster(uplink_gbps=200*bw,checkpoint_gbps=80*bw)
            history=normal(tag,save=False,topology=topology)
            for budget in BUDGETS:
                mask,route,survival=decisions[budget,slot,port]
                options=(dict(operating_day=operating[budget,slot,port],checkpoint_reservation=reservations[slot,port],
                             recovery_placement=ReservedSeats("deadline")) if preventive else
                         dict(operating_day=plant[-1],checkpoint_reservation={}))
                operator=PortRecovery(tag,port,slot,6,history,link_scale=bw,wiring=(route,survival,plant[0]),
                    controller=m,resume_idle_prefix=True,**options)
                outcome=operator.run()[0]
                records.append(dict(method=m,sample=sample,budget=budget,slot=slot,failed_port=port+1,
                    mask_A=mask[0],mask_B=mask[1],mask_C=mask[2],bandwidth_factor=bw,
                    affected_jobs=outcome["affected_jobs"],native_jobs=outcome["native_jobs"],
                    durable_jobs=outcome["durable_jobs"],transferred_racks=outcome["electrically_transferred_racks"],
                    migrated_GB=outcome["restored_payload_GB"],rollback_server_s=outcome["rollback_at_fault_server_s"],
                    debt_server_s=outcome["final_debt_server_s"],shortfall_server_s=outcome["interrupted_service_server_s"],
                    healthy_due_server_s=outcome["healthy_due_shortfall_server_s"],
                    recovery_USD=outcome["recovery_electricity_USD"],restored=bool(outcome["all_restored"])))
        return records


def audit(data):
    primary=pd.read_csv(OUT/"r7_paired_faults.csv")
    keys=["method","sample"]; fields=["slot","failed_port","mask_A","mask_B","mask_C","bandwidth_factor","debt_server_s","shortfall_server_s","recovery_USD","restored"]
    base=data[data.budget==9].set_index(keys).sort_index();p=primary.set_index(keys).sort_index()
    if len(data)!=len(BUDGETS)*128 or data.duplicated(["budget",*keys]).any() or not base.index.equals(p.index):
        raise ArithmeticError("Missing paired standby comparison")
    if not np.allclose(base[fields].to_numpy(dtype=float),p[fields].to_numpy(dtype=float),rtol=1e-10,atol=1e-6):
        raise ArithmeticError("Nominal reserve fails to reproduce a published fault")
    if not ((data.debt_server_s<=1e-6)&(data.shortfall_server_s<=1e-6)).equals(data.restored):
        raise ArithmeticError("Reserve success disagrees with service ledger")
    if not (data.groupby(["budget","sample"])[["mask_A","mask_B","mask_C","slot","failed_port","bandwidth_factor"]].nunique()==1).all(axis=None):
        raise ArithmeticError("Standby comparison changed a sample or its hardware")
    system=data.restored&(data.healthy_due_server_s<=1e-6)
    return data.assign(system_restored=system).pivot_table(index="budget",columns="method",values="system_restored",aggfunc="sum").loc[list(BUDGETS),list(METHODS)]


def run(preventive=False):
    if preventive:
        data=pd.DataFrame(replay_method("M4",preventive=True))
        if len(data)!=32*len(BUDGETS) or data.duplicated(["budget","sample"]).any():
            raise ArithmeticError("Missing preventive replay")
        data["system_restored"]=data.restored&(data.healthy_due_server_s<=1e-6)
        data.to_csv(OUT/"r7_preventive_sensitivity.csv",index=False)
        print(data.groupby("budget").system_restored.sum().to_string())
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[r for arm in pool.map(replay_method,METHODS) for r in arm]
    data=pd.DataFrame(rows)
    table=audit(data)
    data.to_csv(OUT/"r7_reserve_sensitivity.csv",index=False)
    print(table.to_string())


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preventive",action="store_true")
    run(cli.parse_args().preventive)
