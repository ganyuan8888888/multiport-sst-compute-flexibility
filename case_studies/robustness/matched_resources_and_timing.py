"""Common standby for the independent parameter draws; full 390-cohort online timing."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT

def faults():
    from paired_parameter_trials import method_trials
    z=pd.read_csv(OUT/"gang_predecessor_equal_racks.csv").query("racks==9")
    masks={s:tuple(map(int,g.iloc[0])) for s,g in z.groupby("fault_slot")[["mask_A","mask_B","mask_C"]]}
    cols=pd.read_csv(OUT/"paired_device_fabric_trials.csv",nrows=0).columns
    rows=[]
    for m in ("M1","M2","M3","M4ramp14"):
        new=pd.DataFrame(method_trials(m,policy="M4" if m.startswith("M4") else m,rack_masks=masks),columns=cols)
        new["armed_racks"]=9
        for c in "ABC":new["mask_"+c]=new.slot.map(lambda slot:masks[slot][ord(c)-65])
        rows.append(new)
    received=pd.concat(rows,ignore_index=True)
    keys=["slot","failed_port","leak_P","leak_A","leak_B","leak_C","thermal_factor","bandwidth_factor","mask_A","mask_B","mask_C"]
    if len(received)!=128 or received.groupby("sample")[keys].nunique().max().max()!=1:
        raise ArithmeticError("Unmatched out-of-sample draws")
    received.to_csv(OUT/"matched_nine_rack_device_fabric.csv",index=False)

def timing():
    from historical_daily_optimization import unit
    from dispatch import base
    from network import background
    from commutation_surrogate import LossSurface
    inp=base();price=inp[1]["price"];bg=background();surface=LossSurface()
    ramps=np.load(OUT/"reference_M1_training_scenarios.npz")["ramps"]
    rows=[]
    for j in range(3):
        for k in range(4):
            m=("M1","M2","M3","M4")[(j+k)%4]
            row=unit(0,"nominal_clock_"+str(j),bg,bg,m,price,inp,surface,ramps,all_jobs=True)
            rows.append(row);print(m,j,row["optimization_s"],flush=True)
    table=pd.DataFrame(rows)
    if len(table)!=12 or not table.released.eq(390).all():raise ArithmeticError("Unmatched scheduling horizon")
    table.to_csv(OUT/"matched_full_online_clocks.csv",index=False)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["faults","timing"]);args=parser.parse_args()
    with threadpool_limits(1):
        (faults if args.stage=="faults" else timing)()
