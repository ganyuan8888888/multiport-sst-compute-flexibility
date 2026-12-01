"""Retest the registered 32 faults and a separately seeded 32-fault cohort.

The three common physical positions and each preventive queue rule are selected
from the day-ahead endpoint replays, before opening either cohort in this module.
"""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from r7_paired_days import DatedExperiment, METHODS
from r7_paired_faults import SLOTS, setup_plants, draw_params, transfer_catalogs, event
from r7_three_rack_design import ledger
from m4_checkpoint_policy import issued_reservations
from requalified_normal import CASES
from rack_transfer import TransferEquipment

COHORTS={"registered":14323, "independent":342629}
PHYSICAL=["slot","failed_port","leak_P","leak_A","leak_B","leak_C","thermal_factor","bandwidth_factor"]
MASK_COLS=["mask_A","mask_B","mask_C"]
EVENT_COLS="method sample begin_s end_s gross_A_kW gross_B_kW gross_C_kW bank_A_kW bank_B_kW bank_C_kW winding_A start_C end_C".split()
BIN_COLS=["method","sample","sec","max_winding_A","max_junction_C"]


def protocol():
    layout=pd.read_csv(OUT/"r7_three_rack_layout.csv").set_index("slot")
    if not layout.index.is_unique or set(layout.index)!=set(SLOTS):
        raise ValueError("The disclosed conditional policy requires a single prefault layout at every slot")
    masks={s:tuple(map(int,row)) for s,row in layout[MASK_COLS].iterrows()}
    if any(sum(bin(v).count("1") for v in mask)!=3 for mask in masks.values()):
        raise ArithmeticError("Every layout must contain exactly three armed racks")
    nominal=ledger(CASES["M4"],1.)
    rules={}
    for s,row in layout.iterrows():
        for port,suffix in enumerate("ABC"):
            mode=row["mode_"+suffix]
            if mode not in ("issued","reserved"):raise ValueError(mode)
            rules[s,port]=issued_reservations(nominal,s,port) if mode=="reserved" else None
    return masks,rules


def audit(frame,curves,pieces,label,refined=False):
    key=["method","sample"]
    f=frame.set_index(key).sort_index()
    if len(f)!=128 or not f.index.is_unique or set(f.index)!=set((m,i) for m in METHODS for i in range(32)):
        raise ArithmeticError("Unpaired three-rack replay")
    if (frame.groupby("sample")[PHYSICAL+MASK_COLS].nunique()!=1).any(axis=None):
        raise ArithmeticError("Methods received different draws or hardware")
    issued=pd.read_csv(OUT/"r7_three_rack_layout.csv").set_index("slot")
    from r7_checkpoint_shares import NEW_HOLDOUT_SEED
    seed=NEW_HOLDOUT_SEED if label=="holdout" else COHORTS[label]
    draws=qmc.Sobol(8,scramble=True,seed=seed).random_base2(5)
    schedule=[]
    for draw in draws:
        slot,port,leak,thermal,bandwidth=draw_params(draw)
        schedule.append([slot,port+1,*leak,thermal,bandwidth,*issued.loc[slot,MASK_COLS].to_numpy()])
    observed=frame.drop_duplicates("sample").sort_values("sample")[PHYSICAL+MASK_COLS]
    np.testing.assert_allclose(observed.to_numpy(dtype=float),np.array(schedule,dtype=float),rtol=0,atol=2e-14)
    if ((f[["debt_server_s","shortfall_server_s","healthy_shortfall_server_s"]]<=1e-6).all(axis=1)!=f.restored).any():
        raise ArithmeticError("A healthy or affected-port service obligation is missing")
    if ((f.peak_winding_A>32.)|(f.peak_junction_C>100.)).ne(f.safety_violation).any():
        raise ArithmeticError("The physical limits have changed")
    if not np.allclose(f.cost_USD,f.normal_slot_USD+f.recovery_USD,atol=1e-12):
        raise ArithmeticError("Cash total changed")
    if len(curves)!=128*120 or curves.duplicated(key+["sec"]).any() or set(curves.sec)!=set(range(15,1801,15)):
        raise ArithmeticError("Missing thermal or winding-current bins")
    totals=curves.groupby(key)[["max_winding_A","max_junction_C"]].max().reindex(f.index)
    np.testing.assert_allclose(totals.to_numpy(),f[["post_winding_A","post_junction_C"]].to_numpy(),atol=1e-8)
    ordered=pieces.sort_values(key+["begin_s"]);g=ordered.groupby(key)
    if (len(g)!=128 or not g.begin_s.min().eq(0.).all() or not g.end_s.max().eq(1800.).all() or
            (ordered.end_s<=ordered.begin_s).any() or (g.end_s.shift()-ordered.begin_s).abs().max()>1e-8):
        raise ArithmeticError("Discontinuous physical mission")
    if label=="registered":
        nine=pd.read_csv(OUT/"r7_paired_faults.csv").set_index(key).sort_index()
        np.testing.assert_allclose(nine[PHYSICAL],f[PHYSICAL],rtol=0,atol=2e-14)
        service=pd.read_csv(OUT/"r7_three_rack_replay.csv").set_index(key).sort_index()
        unchanged=np.ones(len(f),dtype=bool)
        if refined:
            policy=pd.read_csv(OUT/"r7_checkpoint_deployed_rules.csv")
            for r in policy.itertuples():
                unchanged &= ~((f.index.get_level_values("method")=="M4")&(f.slot==r.slot)&(f.failed_port==r.port+1))
        np.testing.assert_allclose(f.debt_server_s[unchanged],service.debt_server_s[unchanged],atol=1e-6)
        np.testing.assert_allclose(f.shortfall_server_s[unchanged],service.inference_shortfall[unchanged],atol=1e-6)
        np.testing.assert_allclose(f.healthy_shortfall_server_s[unchanged],service.healthy_shortfall[unchanged],atol=1e-6)
        if not service.success[unchanged].equals(f.restored[unchanged]):raise ArithmeticError("Independent service ledgers disagree")


def run(refined=False):
    with threadpool_limits(1):
        exp=DatedExperiment()
        exp.standby=3*TransferEquipment().armed_standby_w/1000.
        plants=setup_plants(exp)
        start=perf_counter();masks,rules=protocol()
        secondary={}
        cohorts=dict(COHORTS);prefix="r7_three_"
        if refined:
            from r7_checkpoint_shares import healthy_writes,build_policy,NEW_HOLDOUT_SEED
            nominal=ledger(CASES["M4"],1.)
            for r in pd.read_csv(OUT/"r7_checkpoint_deployed_rules.csv").itertuples():
                params=(r.healthy_share,r.restore_share,r.commit_share,r.order)
                policy=build_policy(healthy_writes(nominal,r.slot,r.port),params)
                policy.allow_refresh=bool(r.allow_refresh)
                secondary[r.slot,r.port]=policy,r.order
            cohorts["holdout"]=NEW_HOLDOUT_SEED
            prefix="r7_three_refined_"
        rule_seconds=perf_counter()-start
        books=transfer_catalogs(plants,masks,prefix+"transfer_setup.csv")
        pd.DataFrame([dict(rule_setup_s=rule_seconds,link_low=.60,link_high=1.25)]).to_csv(OUT/(prefix+"rule_setup.csv"),index=False)
        for label,seed in cohorts.items():
            values=[];bins=[];segments=[]
            for k,x in enumerate(qmc.Sobol(8,scramble=True,seed=seed).random_base2(5)):
                slot,port,_,_,_=draw_params(x)
                for m in METHODS[k%4:]+METHODS[:k%4]:
                    policy,order=secondary.get((slot,port),(None,"deadline")) if m=="M4" else (None,"deadline")
                    row,trace,events=event(m,plants[m],masks[slot],k,x,exp.price,exp.standby,
                        reference_prefix=k in (0,15,31),catalog=books[m],rack_budget=3,
                        checkpoint_weights=rules[slot,port] if m=="M4" else None,bandwidth_policy=policy,seat_order=order)
                    values.append(row);bins.extend(trace);segments.extend(events)
                if (k+1)%8==0:print(label,k+1,"matched samples replayed",flush=True)
            f=pd.DataFrame(values).sort_values(["method","sample"])
            curves=pd.DataFrame(bins,columns=BIN_COLS)
            pieces=pd.DataFrame(segments,columns=EVENT_COLS)
            audit(f,curves,pieces,label,refined=refined)
            for suffix,data in (("faults",f),("bins",curves),("events",pieces)):
                data.to_csv(OUT/(prefix+label+"_"+suffix+".csv"),index=False)
            print(label,f.groupby("method").agg(restored=("restored","sum"),unsafe=("safety_violation","sum"),
                    median=("cost_USD","median"),p95=("elapsed_ms",lambda v:v.quantile(.95))).to_string(),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined",action="store_true")
    run(parser.parse_args().refined)
