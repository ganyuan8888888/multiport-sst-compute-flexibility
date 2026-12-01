"""R6 common physical rack positions and the independent contribution of prefault placement."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import normal
from inputs import OUT
from m4_checkpoint_policy import issued_reservations
from m4_fault_recourse import balance_after_trip
from m4_firm_policy import TAG
from mission_domain_trials import fault_missions
from rack_transfer import decide_fault, rack_loads
from requalified_normal import CASES
from standby_gang_predecessor import SLOTS, prospective_cost, select_mask
from task_recovery import PortRecovery


POLICIES=dict(CASES,M4=TAG)
LEVELS=(0,3,6,9,12)


def fixed_mask(budget):
    # Install one base rack at A,B,C in physical index order, then the next rack.
    # The layout is independent of all schedules, fault times, thermal states and outcomes.
    if not 0<=budget<=12:
        raise ValueError("Twelve physical positions are available")
    bits=[0,0,0]
    for position in range(budget):
        bits[position%3] |= 1 << (position//3)
    return tuple(bits)


def snapshot():
    # Record the counterfactuals before launching the event replays.
    audit=pd.DataFrame([dict(budget=b,method=m,rule="fixed",mask_A=a,mask_B=c,mask_C=d)
                        for b in LEVELS for m in POLICIES for a,c,d in [fixed_mask(b)]])
    audit.to_csv(OUT/"r6_installed_rack_plan.csv",index=False)


def run_method(method):
    with threadpool_limits(1):
        tag=POLICIES[method]
        foundation=rack_loads(tag)
        history=normal(tag,save=False)
        planned={s:prospective_cost(s,foundation,history) for s in SLOTS} if method=="M4" else {}
        # The checkpoint priority is a control issued by M4 with its own day-ahead plan.
        queues={(s,p):issued_reservations(history,s,p) for s in SLOTS for p in range(3)} if method=="M4" else {}
        experiment=[]
        for budget in LEVELS:
            for slot in SLOTS:
                fixed=fixed_mask(budget)
                rules=[("fixed",fixed)]
                if method=="M4":
                    rules.append(("own_preventive",select_mask(planned[slot],budget)))
                seen={}
                for label,mask in rules:
                    if sum(bin(int(x)).count("1") for x in mask)!=budget:
                        raise ArithmeticError("Unequal hot-standby count")
                    if mask not in seen:
                        by_port=[]
                        for p in range(3):
                            _,route,ride,_,_=decide_fault(method,slot,p,foundation,override=mask,arm_limit=budget)
                            post=balance_after_trip(foundation[3],foundation[0],p,slot,route,ride) if method=="M4" else foundation[3]
                            event=PortRecovery(tag,p,slot,6,history,wiring=(route,ride,foundation[0]),operating_day=post,
                                               checkpoint_reservation=queues.get((slot,p))).run()[0]
                            by_port.append(event)
                        seen[mask]=by_port
                    experiment.extend(dict(z,method=method,budget=budget,rule=label,
                                           mask_A=mask[0],mask_B=mask[1],mask_C=mask[2]) for z in seen[mask])
            print(method,"installed",budget,flush=True)
        data=pd.DataFrame(experiment)
        data.to_csv(OUT/f"r6_rack_positions_{method}.csv",index=False)
        nine={s:fixed_mask(9) for s in SLOTS}
        mission_name=f"r6_fixed_positions_{method}_missions.csv"
        kwargs=dict(bank_policy=balance_after_trip,checkpoint_plan=issued_reservations) if method=="M4" else {}
        cases=fault_missions((tag,),mission_name,policy=method,rack_masks=nine,**kwargs).assign(method=method)
        prior=data.query("rule=='fixed' and budget==9")
        paired=prior.merge(cases,on=["fault_slot","failed_port"],validate="one_to_one",suffixes=("_event","_mission"))
        for col in ("all_restored","last_durable_s","initial_debt_server_s","final_debt_server_s","native_jobs","rollback_at_fault_server_s","restored_payload_GB"):
            if len(paired)!=18 or not np.allclose(paired[col+"_event"],paired[col+"_mission"],rtol=0,atol=1e-7):
                raise ArithmeticError(f"Physical replay disagrees for {method} {col}")
        cases.to_csv(OUT/f"r6_fixed_positions_{method}_cases.csv",index=False)
        return method


def summarize():
    # Put the original M4 operating schedule through the same static nine-rack experiment.
    old_tag=CASES["M4"]
    masks={s:fixed_mask(9) for s in SLOTS}
    old=fault_missions((old_tag,),"r6_static_before_m4_missions.csv",policy="M4",rack_masks=masks)
    old.assign(method="M4").to_csv(OUT/"r6_static_before_m4_cases.csv",index=False)
    physics=[]
    cases=[]
    for m in POLICIES:
        physics.append(pd.read_csv(OUT/f"r6_fixed_positions_{m}_missions.csv").assign(method=m))
        cases.append(pd.read_csv(OUT/f"r6_fixed_positions_{m}_cases.csv",float_precision="round_trip"))
    trajectories=pd.concat(physics,ignore_index=True)
    outages=pd.concat(cases,ignore_index=True)
    trajectories.to_csv(OUT/"r6_fixed_positions_missions.csv",index=False)
    outages.to_csv(OUT/"r6_fixed_positions_cases.csv",index=False)
    previous_traces=pd.read_csv(OUT/"r6_static_before_m4_missions.csv").assign(method="M4")
    pd.concat([trajectories[trajectories.method!="M4"],previous_traces],ignore_index=True).to_csv(OUT/"r6_static_before_missions.csv",index=False)
    pd.concat([outages[outages.method!="M4"],old.assign(method="M4")],ignore_index=True).to_csv(OUT/"r6_static_before_cases.csv",index=False)
    rows=pd.concat([pd.read_csv(OUT/f"r6_rack_positions_{m}.csv") for m in POLICIES],ignore_index=True)
    if rows.duplicated(["method","budget","rule","fault_slot","failed_port"]).any() or len(rows)!=450:
        raise ArithmeticError("Incomplete 18-case paired rack experiment")
    rows["observed_s"]=np.where(rows.all_restored,rows.last_durable_s,1800.)
    grouped=rows.groupby(["budget","rule","method"])
    overview=grouped.agg(cases=("all_restored","size"),fully_restored=("all_restored","sum"),
                    affected_jobs=("affected_jobs","sum"),native_jobs=("native_jobs","sum"),
                    owed_server_s=("initial_debt_server_s","sum"),unfinished_server_s=("final_debt_server_s","sum"),
                    rollback_server_s=("rollback_at_fault_server_s","mean"),migration_GB=("restored_payload_GB","mean"),
                    observed_s=("observed_s","mean"),recovery_USD=("recovery_electricity_USD","mean")).reset_index()
    overview["work_recovered_pct"]=100*(1-overview.unfinished_server_s/overview.owed_server_s)
    overview.to_csv(OUT/"r6_rack_position_summary.csv",index=False)
    rows.to_csv(OUT/"r6_rack_position_cases.csv",index=False)
    print(overview[["budget","rule","method","fully_restored","affected_jobs","native_jobs","observed_s"]].to_string(index=False),flush=True)
    from r6_checkpoint_accounts import run as checkpoint_account
    checkpoint_account(TAG,"r6_fixed_positions_cases.csv",fixed_positions=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    if not args.summarize:
        snapshot()
        with ProcessPoolExecutor(max_workers=4) as executor:
            list(executor.map(run_method,POLICIES))
    summarize()
