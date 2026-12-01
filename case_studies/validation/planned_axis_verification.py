"""Direct physical coordinates requested by the plan, alongside each approved manuscript panel."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT,ROOT
from dispatch import base
from recovery import kernel,snapshot
from recovery_geometry import ForwardOracle
from electrical import VDC,terminal,CELLS,flow_phi,exact_cycle,BusModel

def winding_halfhours(d, filename):
    currents=[];reference=32.0
    for slot,(load,command) in enumerate(zip(d["load"],d["battery"])):
        target=(load-command)*1000.
        phase=flow_phi(target);power,rms=exact_cycle(phase/(2*np.pi),np.full(4,VDC))
        if max(abs(power[1:]*CELLS+target))>2e-4 or max(abs(rms-d["rms"][slot]))>1e-5:
            raise ArithmeticError("The published winding record disagrees with independent event integration")
        currents.append(rms)
    raw=np.asarray(currents).reshape(48,6,4);peak=raw.max(axis=1)
    records=[(h,h*.5+.25,port,6*h+int(raw[h,:,j].argmax()),peak[h,j],reference,reference-peak[h,j])
             for h in range(48) for j,port in enumerate(("Primary","A","B","C"))]
    pd.DataFrame(records,columns="half_hour time_h winding peak_slot winding_RMS_A reference_A remaining_A".split()).to_csv(OUT/filename,index=False)


def evidence():
    from requalified_normal import CASES
    d=np.load(OUT/f"day_{CASES['M4']}.npz");at=168;bat=1e3*d["battery"][at]
    winding_halfhours(d,"issued_winding_halfhours.csv")
    net=1e3*(d["load"][at]-d["battery"][at]);sweep=np.load(OUT/"original_operating_sweeps.npz")
    rows=[]
    for a in sweep["exchange_kW"]:
        target=np.r_[a*1000.,net[1:]];phi=flow_phi(target)
        _,rms=exact_cycle(phi/(2*np.pi),np.full(4,VDC))
        if max(abs(-CELLS*terminal(phi)[1:]-target))>2e-4:raise ArithmeticError("Single-port power mismatch")
        rows.append((a,net[1]/1000.,net[2]/1000.,rms[2],rms[3],28-rms[2],28-rms[3],BusModel(target+bat,bat).alpha))
    pd.DataFrame(rows,columns="A_kW held_B_kW held_C_kW winding_B_RMS_A winding_C_RMS_A B_headroom_A C_headroom_A decay_s".split()).to_csv(OUT/"isolated_port_power_sweep.csv",index=False)
    jobs,ctx,idle,active=base();ref=d;fault=2
    nodes=ref["seats"][at].copy();dem=ctx["inference"][at];bank=ref["energy"][at-1]
    records=[];oracles={c:ForwardOracle(c) for c in range(11)}
    for T in np.arange(38.,88.1,2.):
        for occupied in range(int(dem[0]),25):
            n=nodes.copy();n[0]=occupied
            p=(24*idle[0]+12+active[0]*(.86*dem[0]+occupied-dem[0]))
            c,e,h,need=snapshot(fault,n,bank,np.full(3,T),ref["pending"][at,fault],dem)
            upper=int(kernel(c)[0,e,h,0]);witness=oracles[c].boundary(e,h,0,6)
            if max(-1,upper)!=witness:raise ArithmeticError("Temperature/power frontier fails independent forward game")
            records.append((T,occupied,p,e,need,max(-1,upper),witness))
    pd.DataFrame(records,columns="initial_C healthy_A_servers healthy_A_kW energy_bin target_debt reverse_boundary forward_boundary".split()).to_csv(OUT/"fault_temperature_port_frontier.csv",index=False)
    records=[]
    for soc in np.linspace(.15,.9,76):
        c,e,h,_=snapshot(fault,nodes,np.full(3,200*soc),ref["Tj"][at-1,1:])
        for horizon in (3,4,5,6):
            bound=max(-1,int(kernel(c,horizon)[0,e,h,0]))
            if bound!=oracles[c].boundary(e,h,0,horizon):raise ArithmeticError("SOC frontier failed independent replay")
            records.append((soc,5*horizon,c,e,h,bound))
    pd.DataFrame(records,columns="SOC deadline_min healthy_capacity energy_units thermal_bin max_debt".split()).to_csv(OUT/"fault_soc_backlog_deadlines.csv",index=False)
    for oracle in oracles.values():oracle.feasible.cache_clear()


if __name__ == "__main__":
    evidence()
