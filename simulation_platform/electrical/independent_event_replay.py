"""Independent carrier-mean, package-mesh and hybrid rack reference trajectories."""
import argparse
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits
from rack_transfer import TransferEquipment,local_trajectory
from electrical import BusModel
from conjugate_thermal import ColdPlateModule
from inputs import OUT

def mean_waveforms(prefix=""):
    reports=[];bundle={}
    for k in (1,2):
        init=np.loadtxt(OUT/f"{prefix}closed_init_{k}.csv",delimiter=",")
        tr=np.loadtxt(OUT/f"{prefix}closed_replay_{k}.csv",delimiter=",")
        p,b,p1,b1=[init[i:i+3] for i in (9,12,15,18)]
        model=BusModel(p,b)
        delta=np.r_[p1-p,b1-b]
        change=.0035
        def run(left,right,ds,state):
            return solve_ivp(lambda u,x:model.rhs(u,x,lambda _:ds),(left,right),state,
                             method="DOP853",atol=1.e-10,rtol=3.e-9,dense_output=True,max_step=1e-5)
        pre=run(0.,change,np.zeros(6),model.x)
        post=run(change,.012,delta,pre.y[:,-1])
        data=[]
        # Match the Simscape time integral over each full carrier period, including the irregularly oversampled gate edges.
        edges=np.arange(241)*50.e-6
        for i,(a,bound) in enumerate(zip(edges[:-1],edges[1:])):
            q=np.r_[a,tr[(tr[:,0]>a+1e-12)&(tr[:,0]<bound-1e-12),0],bound]
            uq=np.unique(q)
            full=np.stack([np.interp(uq,tr[:,0],tr[:,p]) for p in (1,2,3)],1)
            sample=np.linspace(a,bound,17)
            reduced=(pre if bound<=change+1e-12 else post).sol(sample)[:3].T
            means=np.trapz(full,uq,axis=0)/(bound-a)
            other=np.trapz(reduced,sample,axis=0)/(bound-a)
            data.append([(a+bound)/2,*means,*other])
        data=np.array(data);bundle["case"+str(k)]=data
        for p in range(3):
            diff=data[:,1+p]-data[:,4+p]
            reports.append((k,p+1,len(diff),abs(diff).mean(),np.sqrt(np.mean(diff**2)),abs(diff).max()))
    np.savez_compressed(OUT/(prefix+"averaged_independent_windows.npz"),**bundle)
    pd.DataFrame(reports,columns=["case","port","cycles","MAE_V","RMSE_V","peak_V"]).to_csv(OUT/(prefix+"independent_window_errors.csv"),index=False)

def independent_contact(source="rack_circuits_M4_6.csv", prefix=""):
    cfg=TransferEquipment()
    rows=pd.read_csv(OUT/source).query("slot==168 and failed_port==2").sort_values("rack")
    output={};audit=[]
    for case in rows.itertuples():
        dead=case.connect_s
        rate=1/.00028;line=cfg.series_inductance;R=cfg.contact_resistance
        power=case.nominal_rack_kW*1000.;C=cfg.capacitance(1);leak=1/cfg.discharge_resistance
        original,post=local_trajectory(cfg,1,case.nominal_rack_kW,bool(case.armed),1.15,samples=721)
        def free(t,s):
            return [(-power/max(s[0],1)-s[0]*leak)/C,0.]
        def uv(t,y):return y[0]-cfg.undervoltage
        uv.terminal=True;uv.direction=-1
        result=solve_ivp(free,(0,dead),[800.,0.],method="Radau",rtol=8.e-10,atol=1.e-10,events=uv,dense_output=True)
        lost=bool(len(result.t_events[0]))
        contact=result.y[:,-1].copy()
        if lost:contact[0]*=np.exp(-leak*(dead-result.t[-1])/C)
        def energized(t,y):
            v,i=y
            cable=np.clip((min(max((800-v)/R,0.),cfg.rack_current_limit)-i)*rate,
                          min(0.,(-v-R*i)/line),max(0.,(800-v-R*i)/line))
            current=i-v*leak-(0. if lost else power/v)
            return [current/C,cable]
        after=solve_ivp(energized,(dead,post[-1,0]),contact,method="Radau",
                        rtol=7e-9,atol=3.e-9,max_step=.00008,dense_output=True)
        if not (result.success and after.success):raise ArithmeticError("Implicit contact replay failed.")
        x=np.r_[np.linspace(0,dead,141,endpoint=False),post[:,0]]
        sec=x[:141];sref=800.*np.ones_like(sec)
        sq=(800.**2+power/leak)*np.exp(-2*leak*sec/C)-power/leak
        tc=-.5*C/leak*np.log((cfg.undervoltage**2+power/leak)/(800.**2+power/leak))
        sref=np.where(sec<tc,np.sqrt(np.maximum(sq,0)),cfg.undervoltage*np.exp(-np.maximum(sec-tc,0)*leak/C))
        ref=np.c_[np.r_[sref,post[:,1]],np.r_[np.zeros(len(sec)),post[:,2]]]
        freevals=result.sol(np.minimum(sec,result.t[-1]))
        if lost:freevals[0]*=np.exp(-leak*np.maximum(sec-result.t[-1],0)/C)
        cross=np.vstack((freevals.T,after.sol(post[:,0]).T))
        diff=cross-ref
        output["rack"+str(case.rack)]=np.c_[x,ref,cross]
        audit.append((case.rack,dead,lost,abs(diff[:,0]).max(),abs(diff[:,1]).max()))
    np.savez_compressed(OUT/(prefix+"independent_rack_waves.npz"),**output)
    pd.DataFrame(audit,columns=["rack","connect_s","lost_before_contact","max_V","max_A"]).to_csv(OUT/(prefix+"independent_rack_errors.csv"),index=False)

def thermal_windows(source="package_M4_mission.csv",out="paired_mesh_mission.csv"):
    m=ColdPlateModule(2)
    # Chronological warm-up uses the identical powers from the full coarse-mesh mission.
    ref=pd.read_csv(OUT/source)
    state=m.initial();rows=[]
    for row in ref.itertuples():
        state,audit=m.advance(state,np.array([row.high_W,row.low_W]),300.,38.)
        peak=m.mesh.junction_peak(state.solid).max()
        rows.append((row.slot,m.dimension,row.max_die_C,peak,row.max_outlet_C,state.water[:,-1].max(),audit.closure_J))
    pd.DataFrame(rows,columns=["slot","fine_cells","coarse_die_C","fine_die_C","coarse_outlet_C","fine_outlet_C","closure_J"]).to_csv(OUT/out,index=False)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "mesh" in sys.argv:thermal_windows()
        else:mean_waveforms();independent_contact()
