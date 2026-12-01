"""Precompute the M4 battery/P–Q contingency branch for a sustained, declared weak source.
The four native schedules and the common-relaxation engineering study remain independently
executable. No comparator observation is an input to this contingency optimization.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from recovery import kernel,snapshot,EMAX,HOTMAX
from network import background
from voltage_limit_study import secure_import_limits,schedule,trajectory
from trajectory_certificate import Interval,enclose_link,ElectrothermalMemory
from region_certificate import ThermalMemory


def derive_floors(day,arrivals):
    periods=len(day["seats"])
    bounds=np.empty((periods,3));hot_ceiling=np.empty((periods,3),int)
    for t in range(periods):
        for j in range(3):
            cap,_,_,debt=snapshot(j,day["seats"][t],np.full(3,178.),np.full(3,88.),
                                    day["pending"][t,j],arrivals[t])
            table=kernel(cap)[0,:,:,0]
            eligible=np.flatnonzero(table[EMAX]>=debt)
            if not eligible.size:raise ValueError(f"No admitted recovery at {t}, port {j}")
            # The largest attainable thermal bin gives a conservative floor on healthy storage.
            h=int(eligible[-1]);exact=np.flatnonzero(table[:,h]>=debt)
            bounds[t,j]=72.+1.5*int(exact[0])+1e-6
            hot_ceiling[t,j]=h
    return bounds,hot_ceiling


def verify_endpoints(d,arrivals,bat,energy,thermal_bins):
    mem=ElectrothermalMemory.inherit(ThermalMemory(np.zeros((4,3)),0.))
    output=[]
    for t,(load,dispatch) in enumerate(zip(d["load"],bat)):
        start=mem.junction().hi
        fast=enclose_link(Interval.constant(1000.*load),Interval.constant(1000.*dispatch))
        if fast is None:raise ValueError("Unverified commutation branch")
        mem,peak=mem.advance(fast.winding,300.,88.)
        initial=energy[t-1] if t else np.full(3,100.)
        slack=[]
        for j in range(3):
            for stored,temp in ((initial,start),(energy[t],peak)):
                cap,e,h,need=snapshot(j,d["seats"][t],stored,temp[1:],d["pending"][t,j],arrivals[t])
                slack.append(kernel(cap)[0,e,h,0]-need)
        output.append((t,fast.alpha,np.max(peak),np.min(np.array([38.,28.,28.,28.])-fast.winding.hi),
                       .85-max(fast.phase.worst_abs()),min(slack),*thermal_bins[t]))
    return pd.DataFrame(output,columns="slot decay_bound_s peak_junction_bound_C winding_headroom_A phase_headroom_rad recovery_slack min_A_bin min_B_bin min_C_bin".split())


def run():
    d=dict(np.load(OUT/"day_M4ramp14.npz"));arrival=np.load(OUT/"day_input.npz");load=d["load"]
    bg=background();pair,thermal=derive_floors(d,arrival["inference"])
    cap=secure_import_limits(bg);loss=d["pg"]-(load-d["battery"]).sum(1)
    candidates=[];best=None
    for k in range(3):
        # The one-kW guard covers nonlinear AC losses between successive dispatch iterates.
        bat,en,gap=schedule(load,arrival["price"],cap,43.,loss+1.,survivor_floor=pair)
        ledger,loss,score=trajectory("M4ramp14","Inverse-energy branch",load,bat,en,d["q"],
                                      bg,arrival["price"],d["seats"],d["pending"],arrival["inference"])
        proof=verify_endpoints(d,arrival["inference"],bat,en,thermal)
        accepted=(not score[0] and proof.decay_bound_s.min()>=6. and proof.peak_junction_bound_C.max()<=88.
                  and proof.winding_headroom_A.min()>=-1e-8 and proof.phase_headroom_rad.min()>=0.
                  and proof.recovery_slack.min()>=0.)
        candidates.append((k+1,accepted,int(5*score[1]),gap,proof.recovery_slack.min(),score[2]/12.,score[3]))
        if accepted and (best is None or score[1:]<best[0]):
            best=score[1:],ledger,proof,bat,en
    runs=pd.DataFrame(candidates,columns="iteration accepted violation_min solver_gap min_recovery_slack integrated_violation_puh purchase_and_throughput_USD".split())
    runs.to_csv(OUT/"M4_weak_source_candidates.csv",index=False)
    if best is None:raise ValueError("No physically certified contingent command")
    _,ledger,proof,bat,en=best
    ledger.merge(proof,on="slot",validate="one_to_one").to_csv(OUT/"M4_weak_source_branch.csv",index=False)
    np.savez_compressed(OUT/"M4_weak_source_commands.npz",load=load,battery=bat,energy=en,survivor_floor=pair,hot_bin=thermal)

if __name__=="__main__":
    with threadpool_limits(1):run()
