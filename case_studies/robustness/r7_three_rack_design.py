"""Choose three armed racks before a fault using the known day and both link endpoints.

Enumerate every allocation of the three physical positions. A trip affects only
the mask on its own port. Each conditional response is solved once and combined
across ports, without using the 32 held-out manufacturing and link draws.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from r7_paired_days import DatedExperiment,METHODS
from r7_paired_faults import SLOTS,setup_plants,draw_params
from requalified_normal import CASES
from rack_transfer import TransferEquipment,local_trajectory,decide_fault
from checkpoints import normal
from fabric import DirectedTopology
from task_recovery import PortRecovery
from m4_checkpoint_policy import issued_reservations
from r6_zero_recovery import ReservedSeats

ENDPOINTS=(.6,1.25)
MASKS=tuple(x for x in product(range(16),repeat=3) if sum(bin(v).count("1") for v in x)==3)


def ledger(tag,bw):
    return normal(tag,save=False,topology=DirectedTopology.cluster(uplink_gbps=200*bw,checkpoint_gbps=80*bw))


def three_rack_plant(method):
    experiment=DatedExperiment()
    experiment.standby=3*TransferEquipment().armed_standby_w/1000.
    return setup_plants(experiment,(method,))[method]


def recourse(method,plant,slot,port,mask,cache):
    book=TransferEquipment()
    for r,kw in enumerate(plant[0][slot,port]):
        key=book,port,float(kw),(mask[port]>>r)&1,1.15
        if key not in cache:cache[key]=local_trajectory(*key)[0]
    _,route,held,_,_=decide_fault(method,slot,port,plant,override=mask,ride_lookup=cache)
    return route,held,plant[0]


def service(method,plant,slot,port,link,history,wire,weights=None,*,bandwidth_policy=None,order="deadline"):
    staged=weights is not None
    e,_=PortRecovery(CASES[method],port,slot,6,history,controller=method,link_scale=link,
                     wiring=wire,operating_day=plant[-1],resume_idle_prefix=True,
                     checkpoint_reservation=weights if staged else {},
                     recovery_placement=ReservedSeats(order) if staged else None,bandwidth_policy=bandwidth_policy).run()
    deficit=e["final_debt_server_s"]+e["interrupted_service_server_s"]+e["healthy_due_shortfall_server_s"]
    return dict(debt_server_s=e["final_debt_server_s"],inference_shortfall=e["interrupted_service_server_s"],
                healthy_shortfall=e["healthy_due_shortfall_server_s"],deficit=deficit,success=deficit<=1e-6,
                duration_s=e["last_durable_s"],migrated_GB=e["restored_payload_GB"],native=e["native_jobs"],affected=e["affected_jobs"])


def design_slot(slot):
    with threadpool_limits(1):
        begin=perf_counter()
        plant=three_rack_plant("M4");tag=CASES["M4"]
        histories={b:ledger(tag,b) for b in ENDPOINTS};nominal=ledger(tag,1.)
        cache={};rows=[];policies={}
        for port in range(3):
            weights=issued_reservations(nominal,slot,port)
            for mask in range(15):
                triple=tuple(mask if j==port else 0 for j in range(3))
                wires=recourse("M4",plant,slot,port,triple,cache)
                options=[]
                for mode in ("issued","reserved"):
                    branch=[service("M4",plant,slot,port,b,histories[b],wires,
                                    weights if mode=="reserved" else None) for b in ENDPOINTS]
                    for bw,r in zip(ENDPOINTS,branch):
                        rows.append(dict(slot=slot,port=port,mask=mask,mode=mode,bandwidth=bw,**r))
                    options.append(((max(z["deficit"] for z in branch),sum(z["deficit"] for z in branch),
                                     max(z["duration_s"] for z in branch),sum(z["migrated_GB"] for z in branch)),mode))
                policies[port,mask]=min(options)
        def score(mask):
            branch=[policies[p,r][0] for p,r in enumerate(mask)]
            return (sum(z[0]>1e-6 for z in branch),max(z[0] for z in branch),sum(z[1] for z in branch),
                    max(z[2] for z in branch),sum(z[3] for z in branch),mask)
        selected=min(MASKS,key=score)
        record=dict(slot=slot,mask_A=selected[0],mask_B=selected[1],mask_C=selected[2],
                    mode_A=policies[0,selected[0]][1],mode_B=policies[1,selected[1]][1],mode_C=policies[2,selected[2]][1],
                    unavoidable_failing_ports_in_policy_family=score(selected)[0],worst_forecast_debt=score(selected)[1],
                    offline_worker_s=perf_counter()-begin)
        print("3-rack forecast",record,flush=True)
        return record,rows


def replay(arm):
    method,layouts=arm
    with threadpool_limits(1):
        plant=three_rack_plant(method);tag=CASES[method]
        prior=ledger(tag,1.) if method=="M4" else None;cache={};states={};features={}
        for layout in layouts:
            s=layout["slot"]
            mask=tuple(layout["mask_"+p] for p in "ABC")
            for k,p in enumerate("ABC"):
                states[s,k]=recourse(method,plant,s,k,mask,cache)
                features[s,k]=(issued_reservations(prior,s,k) if method=="M4" and layout["mode_"+p]=="reserved" else None)
        rows=[]
        for sample,x in enumerate(qmc.Sobol(8,scramble=True,seed=14323).random_base2(5)):
            s,p,_,_,bw=draw_params(x);prior=ledger(tag,bw)
            row=service(method,plant,s,p,bw,prior,states[s,p],features[s,p])
            rows.append(dict(method=method,sample=sample,slot=s,port=p+1,bandwidth=bw,**row))
        return rows


def run(verify_existing=False):
    with ProcessPoolExecutor(max_workers=4) as pool:
        start=perf_counter()
        result=list(pool.map(design_slot,SLOTS))
        wall=perf_counter()-start
        layouts=[x[0] for x in result]
        if verify_existing:
            held=pd.read_csv(OUT/"r7_three_rack_replay.csv")
        else:
            held=pd.DataFrame([row for arm in pool.map(replay,[(m,layouts) for m in METHODS]) for row in arm])
    branches=pd.DataFrame([row for _,cases in result for row in cases])
    if len(MASKS)!=220 or len(branches)!=6*3*15*2*2 or len(held)!=128 or held.duplicated(["sample","method"]).any():
        raise ArithmeticError("Incomplete three-rack recovery design")
    table=pd.DataFrame(layouts)
    if verify_existing:
        previous=pd.read_csv(OUT/"r7_three_rack_layout.csv").drop(columns="offline_worker_s",errors="ignore")
        pd.testing.assert_frame_equal(previous,table[previous.columns],check_dtype=False,atol=1e-8,rtol=1e-12)
        old_trials=pd.read_csv(OUT/"r7_three_rack_branches.csv")
        pd.testing.assert_frame_equal(old_trials,branches[old_trials.columns],check_dtype=False,atol=1e-7,rtol=1e-12)
    table.to_csv(OUT/"r7_three_rack_layout.csv",index=False)
    pd.DataFrame([dict(racks=3,layouts_per_slot=len(MASKS),contingency_slots=len(SLOTS),
                       max_workers=4,elapsed_s=wall,worker_s=sum(v["offline_worker_s"] for v in layouts))]).to_csv(
        OUT/"r7_three_design_clock.csv",index=False)
    branches.to_csv(OUT/"r7_three_rack_branches.csv",index=False)
    if not verify_existing:
        held.to_csv(OUT/"r7_three_rack_replay.csv",index=False)
    print(held.groupby("method").success.sum().to_string())


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing",action="store_true",help="Remeasure offline design and compare every branch against the recorded solution")
    run(parser.parse_args().verify_existing)
