"""Select only M4's prefault rack configuration from separate endpoint design scenarios."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from checkpoints import normal
from fabric import DirectedTopology
from rack_transfer import TransferEquipment, decide_fault, rack_loads
from requalified_normal import CASES
from standby_gang_predecessor import SLOTS
from task_recovery import PortRecovery
from paired_parameter_trials import method_trials


def evaluate_slot(slot):
    # Given one lost port, this plant routes only racks of that port. Other masks
    # contribute to the common prefault equipment count and standby bill.
    tag=CASES["M4"]
    with threadpool_limits(1):
        records=[]
        foundation=rack_loads(tag)
        for bw in (.60,1.25):
            before=normal(tag,save=False,topology=DirectedTopology.cluster(
                uplink_gbps=200*bw,checkpoint_gbps=80*bw))
            for port,mask,severity in product(range(3),range(16),(.85,1.40)):
                action=[0,0,0];action[port]=mask
                _,routes,ride,_,_=decide_fault("M4",slot,port,foundation,severity=severity,override=action)
                result=PortRecovery(tag,port,slot,6,before,link_scale=bw,
                    wiring=(routes,ride,foundation[0])).run()[0]
                records.append((slot,port,mask,bw,severity,result["final_debt_server_s"],
                    result["rollback_at_fault_server_s"],result["recovery_electricity_USD"],
                    result["last_durable_s"] if result["all_restored"] else 1800.))
        return records


def design(reuse_events=False):
    columns="slot port mask bandwidth severity debt_server_s rollback_server_s recovery_USD completion_s".split()
    if reuse_events:
        trials=pd.read_csv(OUT/"r19d_m4_design_events.csv",float_precision="round_trip")
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:
            trials=pd.DataFrame([row for group in pool.map(evaluate_slot,SLOTS) for row in group],columns=columns)
    if len(trials)!=6*3*16*4 or trials.duplicated(columns[:5]).any():
        raise ArithmeticError("Missing prefault design scenario")
    if not reuse_events:
        trials.to_csv(OUT/"r19d_m4_design_events.csv",index=False)
    foundation=rack_loads(CASES["M4"])
    chosen=[]
    masks=np.asarray(list(product(range(16),repeat=3)),dtype=int)
    counts=np.array([bin(n).count("1") for n in range(16)])[masks].sum(axis=1)
    for slot,rows in trials.groupby("slot"):
        grouped=rows.groupby(["port","mask"],sort=True)
        def values(series):
            return series.unstack("mask").to_numpy()[np.arange(3),masks]
        worst=values(grouped.debt_server_s.max()).max(axis=1)
        total=values(grouped.debt_server_s.sum()).sum(axis=1)
        rollback=values(grouped.rollback_server_s.max()).max(axis=1)
        duration=values(grouped.completion_s.max()).max(axis=1)
        expense=values(grouped.recovery_USD.mean()).mean(axis=1)
        original=decide_fault("M4",slot,0,foundation)[0]
        original_id=np.flatnonzero(np.all(masks==original,axis=1)).item()
        # Keep each port and endpoint at least as recoverable as before. Do not
        # introduce unsaved work to save standby cost.
        admissible=np.ones(len(masks),bool)
        for name in ("debt_server_s","rollback_server_s","recovery_USD","completion_s"):
            for _,case in rows.groupby(["bandwidth","severity"]):
                physical=values(case.set_index(["port","mask"])[name])
                admissible &= np.all(physical<=physical[original_id]+1e-6,axis=1)
        feasible=np.flatnonzero(admissible)
        ordered=np.lexsort((feasible,expense[feasible],duration[feasible],counts[feasible],
                            rollback[feasible],total[feasible],worst[feasible]))
        k=feasible[ordered[0]]
        chosen.append((slot,*original,*masks[k],int(counts[original_id]),int(counts[k]),
            int(admissible.sum()),worst[k],total[k],rollback[k],duration[k]))
    result=pd.DataFrame(chosen,columns=("slot old_A old_B old_C mask_A mask_B mask_C old_racks armed_racks "
        "admissible_masks worst_endpoint_debt total_endpoint_debt worst_endpoint_rollback worst_endpoint_completion_s").split())
    result.to_csv(OUT/"r19d_m4_prefault_masks.csv",index=False)


def test():
    # The three reference policies are reused byte-for-byte at dataframe level.
    previous=pd.read_csv(OUT/"issued_native_device_fabric.csv",float_precision="round_trip")
    actions=pd.read_csv(OUT/"r19d_m4_prefault_masks.csv").set_index("slot")
    masks={s:tuple(map(int,row)) for s,row in actions[["mask_A","mask_B","mask_C"]].iterrows()}
    if set(masks)!=set(SLOTS):raise ValueError("One fixed action is required for each prefault time")
    # method_trials evaluates the held-out 32 joint manufacturing and fabric draws.
    proposed=pd.DataFrame(method_trials(CASES["M4"],policy="M4",rack_masks=masks,
        record_arming=True),columns=previous.columns).assign(method="M4")
    proposed["normal_slot_USD"]+=proposed.standby_USD
    proposed["slot_plus_recovery_USD"]+=proposed.standby_USD
    base=previous[previous.method!="M4"]
    final=pd.concat([base,proposed],ignore_index=True)
    inputs=["method","sample","slot","failed_port","leak_P","leak_A","leak_B","leak_C",
        "thermal_factor","bandwidth_factor","peak_A","peak_C","sst_loss_W"]
    pd.testing.assert_frame_equal(previous[inputs],final[inputs],check_exact=False,rtol=1e-12,atol=1e-12)
    out=OUT/"issued_r19d_device_fabric.csv"
    final.to_csv(out,index=False)
    saved=pd.read_csv(out,float_precision="round_trip")
    pd.testing.assert_frame_equal(base,saved.loc[saved.method!="M4"],check_exact=True)
    def summarize(d,revision):
        return d.groupby("method",sort=False).agg(samples=("sample","count"),timely=("restored","sum"),
            mean_racks=("armed_racks","mean"),mean_debt_server_h=("debt_server_s",lambda a:a.mean()/3600),
            mean_rollback_server_h=("rollback_server_s",lambda a:a.mean()/3600),
            mean_standby_USD=("standby_USD","mean"),mean_event_extra_USD=("recovery_USD","mean"),
            mean_slot_plus_event_USD=("slot_plus_recovery_USD","mean")).reset_index().assign(revision=revision)
    pd.concat([summarize(previous,"native"),summarize(final,"M4 prefault update")]).to_csv(
        OUT/"r19d_native_policy_comparison.csv",index=False)


def independent():
    previous=pd.read_csv(OUT/"issued_native_device_fabric.csv",nrows=0)
    actions=pd.read_csv(OUT/"r19d_m4_prefault_masks.csv").set_index("slot")
    masks={s:tuple(map(int,r)) for s,r in actions[["mask_A","mask_B","mask_C"]].iterrows()}
    rows=[]
    for revision,setting in (("incumbent",None),("refined",masks)):
        frame=pd.DataFrame(method_trials(CASES["M4"],policy="M4",rack_masks=setting,
            record_arming=True,sample_seed=287941),columns=previous.columns)
        frame["normal_slot_USD"]+=frame.standby_USD
        frame["slot_plus_recovery_USD"]+=frame.standby_USD
        rows.append(frame.assign(revision=revision))
    expected=["sample","slot","failed_port","leak_P","leak_A","leak_B","leak_C","thermal_factor","bandwidth_factor"]
    pd.testing.assert_frame_equal(rows[0][expected],rows[1][expected],check_exact=True)
    pd.concat(rows,ignore_index=True).to_csv(OUT/"r19d_m4_new_draws.csv",index=False)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("design","reselect","test","independent","all"),default="all",nargs="?")
    stage=ap.parse_args().stage
    if stage=="reselect":design(reuse_events=True)
    if stage in ("design","all"):design()
    if stage in ("test","all"):test()
    if stage in ("independent","all"):independent()
