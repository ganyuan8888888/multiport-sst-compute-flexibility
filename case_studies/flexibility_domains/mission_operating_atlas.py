"""Full-day thermal, magnetic and voltage headroom under a fixed workload multiplier, and paired historic background replays."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import DATA,OUT
from region_certificate import history
from case_flex_slices import TerminalSection,GridCapability,SourceHeat
from network import sweep
from checkpoints import read_plan,seating

METHODS=("M1","M2","M3","M4")
def seat_mission(method="M4",filename="mission_seat_occupancy.npz"):
    inf=np.load(OUT/"day_input.npz")["inference"].astype(int)
    jobs=read_plan(method)
    physical=seating(jobs,inf)
    state=np.zeros((72,len(inf)),np.uint8)
    owner=np.full((72,len(inf)),-1,int)
    for j in jobs:
        slots=np.array(physical[j.index])+24*j.port
        for age in range(j.duration):
            t=j.start_slot+age
            if np.any(state[slots,t]):raise ValueError("Double booking in per-server mission")
            finish=age+1==j.duration or (age+1)%j.checkpoint_slots==0
            state[slots,t]=3 if finish else 1 if age==0 else 2
            owner[slots,t]=j.index
    for p in range(3):
        for t,n in enumerate(inf[:,p]):
            available=np.flatnonzero(state[24*p:24*(p+1),t]==0)
            if n>len(available):raise ValueError("Inference seats exceed available capacity")
            if n:state[24*p+available[-n:],t]=4
    allocated=np.isin(state,[1,2,3]).reshape(3,24,-1).sum(1).T
    for k in range(len(inf)):
        if allocated[k].sum()!=sum(j.servers for j in jobs if j.start_slot<=k<j.stop_slot):
            raise ValueError("Per-server ledger does not conserve gang occupancy")
    np.savez_compressed(OUT/filename,state=state,job=owner,inference=inf,active=allocated)

def background_records():
    tables=[pd.read_parquet(f,columns=["Time","total_site_electricity_kw","total_site_electricity_kvar"]) for f in sorted(DATA.glob("com_*.parquet"))]
    if any(not table.Time.equals(tables[0].Time) for table in tables):
        raise ValueError("SMART-DS site clocks disagree")
    p=np.sum([table.total_site_electricity_kw for table in tables],axis=0)
    q=np.sum([table.total_site_electricity_kvar for table in tables],axis=0)
    # Day 121 is the original day. The following 30 consecutive background days are held out.
    base=p[120*96:121*96]
    scale=.47/base.ptp()
    qbase=q[120*96:121*96]
    qscale=.47/qbase.ptp()
    out=[]
    for ix in range(121,151):
        start=96*ix
        idx=np.arange(289)/3.
        xp=np.arange(97)
        day_p=.48+scale*(p[start:start+97]-base.min())
        day_q=.48+qscale*(q[start:start+97]-qbase.min())
        out.append((str(tables[0].Time.iloc[start])[:10],np.interp(idx,xp,day_p)[:-1],np.interp(idx,xp,day_q)[:-1]))
    return out

def complex_radial(q_background,p_background,site_p,site_q,site_node,source_pu=1.04):
    from network import case33_cached
    buses,branches=case33_cached
    p_background=np.atleast_1d(p_background)
    q_background=np.broadcast_to(q_background,p_background.shape)
    n0=branches[:,0].astype(int)-1
    n1=branches[:,1].astype(int)-1
    impedance=(branches[:,2]+1j*branches[:,3])/(12.66**2/10)
    demand=(p_background[:,None]*buses[None,:,2]+1j*q_background[:,None]*buses[None,:,3])/10000.
    demand[:,site_node-1]+=(site_p-1j*site_q)/10000.
    volt=np.full(demand.shape,source_pu+0j)
    for itr in range(80):
        load_i=np.conj(demand/volt)
        branch_i=load_i.copy()
        for par,child in zip(n0[::-1],n1[::-1]):
            branch_i[:,par]+=branch_i[:,child]
        updated=volt.copy()
        for par,child,z in zip(n0,n1,impedance):
            updated[:,child]=updated[:,par]-z*branch_i[:,child]
        err=np.max(abs(updated-volt))
        volt=updated
        if err<5e-12:break
    if err>=5e-12:raise ArithmeticError("Thirty-day AC equation did not converge")
    copper=10000.*((abs(branch_i[:,n1])**2)*impedance.real).sum(1)
    source=10000.*(volt[:,0]*np.conj(branch_i[:,0])).real
    balance=source-10000.*demand.real.sum(1)-copper
    if np.max(abs(balance))>4e-7:raise ArithmeticError("Three-phase energy balance did not close")
    return abs(volt),abs(branch_i[:,n1])*10000./(np.sqrt(3)*12.66),copper

def historical_days():
    rows=[]
    plan={m:dict(np.load(OUT/("day_"+m+".npz"))) for m in METHODS}
    paired=background_records()
    for date,basep,baseq in paired:
        for m,d in plan.items():
            v,i,loss=complex_radial(baseq,basep,d["pg"],d["q"],int(d["node"]))
            rows.append((date,m,v.min(),v.max(),i.max(),5*((v<.95)|(v>1.05)).any(axis=1).sum(),5*(i>300.).any(axis=1).sum(),
                         loss.sum()/12.,np.max(d["rms"]),np.max(d["Tj"]),d["fees"].sum()))
    pd.DataFrame(rows,columns=["date","method","vmin","vmax","Imax_A","voltage_violation_min","current_violation_min",
                    "feeder_loss_kWh","winding_max_A","junction_max_C","common_mission_USD"]).to_csv(OUT/"historical_30d_grid.csv",index=False)

def atlas_slots(portion,method="M4"):
    with threadpool_limits(1):
        factor=np.linspace(.74,1.46,31)
        d=dict(np.load(OUT/f"day_{method}.npz"))
        ac=GridCapability()
        rows=[]
        for t in portion:
            mem=history(d,t);bat=d["battery"][t]
            row=[]
            for mul in factor:
                site=TerminalSection.make(d["load"][t]*mul-bat,bat,mem)
                q=np.nan
                if site.thermal_ok():
                    initial=float(max(site.start));heat=SourceHeat.from_temperature(initial)
                    peak,_,_=heat.endpoint(ac.maximum,site,ac.duration)
                    q_at_max,grid,_=ac.apparent_current(site,heat,ac.maximum)
                    available=np.sqrt(3.)*ac.voltage*ac.maximum/1000.
                    if peak<=88. and abs(grid)<=available:
                        q=q_at_max
                    else:
                        q,_=ac.limit_for_history(site,initial)
                row.append([site.decay,site.rms.max(),site.junction.max(),q])
            rows.append(row)
        return portion,np.asarray(rows)

def atlas(method="M4",filename="full_mission_admission_atlas.npz"):
    x=np.arange(288)
    values=np.empty((288,31,4))
    with ProcessPoolExecutor(4) as pool:
        for idx,v in pool.map(atlas_slots,np.array_split(x,12),[method]*12):
            values[idx]=v
    np.savez_compressed(OUT/filename,hour=x/12.,factor=np.linspace(.74,1.46,31),
                        decay=values[:,:,0],current=values[:,:,1],temperature=values[:,:,2],Q_kvar=values[:,:,3])
if __name__=="__main__":
    import sys
    if "atlas" in sys.argv:atlas()
    else:
        seat_mission();historical_days()
