"""Voltage- and current-constrained support intervals and common multiphase stress probes."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from electrical import BusModel, electrical_input
from inputs import OUT
from network import background, sweep, smart_run
from multiphase_powerflow import MultiphaseAC, extract_passive


def smart_day():
    d = {}
    bkg = background()
    for method in ("M1","M2","M3","M4"):
        a = np.load(OUT/f"day_{method}.npz")
        d[method],bus,n = smart_run(a["pg"],a["q"],bkg)
    np.savez_compressed(OUT/"smart_day.npz",**d,bus=bus,nbus=n)


def q_interval_day():
    day=np.load(OUT/"day_M4.npz")
    bkg=background()
    node=int(day["node"])
    p=day["pg"]
    base=day["q"]
    # A negative guard value identifies the violated engineering criterion.
    def feasibility(q, multiplier, weak):
        v, amps, _ = sweep(bkg*multiplier,p,q,node,vsub=1.04 if not weak else 1.02)
        cap = 1250.*v[:,node-1]
        sv = (cap**2-p**2-q**2)/1250.**2
        bounds = np.stack([sv, v.min(axis=1)-.95,1.05-v.max(axis=1),
                           1.-amps.max(axis=1)/300.],axis=1)
        return np.min(bounds,axis=1),np.argmin(bounds,axis=1)
    rows=[]
    # Same scheduled P and same nameplate. Changes in source voltage/loading are
    # explicit stress states. A dense sweep first locates every feasible interval.
    for label,mult,weak in (("recorded",1.,False),("higher demand",1.12,False),
                             ("lower source voltage",1.,True)):
        grid=np.linspace(-1550.,1550.,125)
        feasible=np.stack([feasibility(np.full(len(p),q),mult,weak)[0]>=-1e-11 for q in grid])
        lower_idx=np.argmax(feasible,axis=0)
        upper_idx=len(grid)-1-np.argmax(feasible[::-1],axis=0)
        has=feasible.any(axis=0)
        clustered=np.diff(feasible.astype(np.int8),axis=0)
        if np.any((clustered==1).sum(axis=0)>1) or np.any((clustered==-1).sum(axis=0)>1):
            raise ArithmeticError("A disconnected capability slice requires multiple intervals.")
        for top,bound in ((False,lower_idx),(True,upper_idx)):
            inner=grid[bound].copy()
            outer=grid[np.clip(bound+(1 if top else -1),0,len(grid)-1)].copy()
            for _ in range(27):
                mid=(inner+outer)*.5
                good=feasibility(mid,mult,weak)[0]>=-1e-11
                inner=np.where(good,mid,inner)
                outer=np.where(good,outer,mid)
            accepted,which=feasibility(inner,mult,weak)
            for t in range(len(p)):
                rows.append(dict(case=label,slot=t,direction="upper" if top else "lower",
                                 feasible=bool(has[t]),q_kvar=inner[t] if has[t] else np.nan,
                                 active_constraint=("SST current","minimum voltage","maximum voltage","line current")[which[t]] if has[t] else "no feasible Q",
                                 scheduled_P_kW=p[t],scheduled_Q_kvar=base[t],
                                 endpoint_guard=accepted[t] if has[t] else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"q_support_intervals.csv",index=False)


def severity_study(methods=("M1","M2","M3","M4"),filename="out_of_sample_smart.csv"):
    smart=np.load(OUT/"smart_day.npz")
    model=MultiphaseAC(extract_passive(str(smart["bus"])))
    paths=qmc.Sobol(8,scramble=True,seed=40837).random_base2(7)
    bg=background()
    rows=[]
    for m in methods:
        d=np.load(OUT/f"day_{m}.npz")
        for iid,x in enumerate(paths):
            t=int(288*x[0])
            multiplier=bg[t]*(.82+.48*x[1])
            scale=.965+.055*x[2]
            thermal_ambient=32.+19.*x[3]
            perturbed=d["load"][t]*(.90+.40*x[4:7])
            derating=.88+.12*x[7]
            battery=d["battery"][t]
            start=perf_counter()
            pp=perturbed*1000.
            phi,amps,loss=electrical_input(pp-battery*1000.,temp_guess(thermal_ambient,d["Tj"][t]))
            pg=(perturbed-battery).sum()+loss.sum()/1000.
            q=d["q"][t]
            # Replay the actual committed Q, then apply the current-limited fallback
            # equally to each controller. Record both before- and after-limiting.
            raw=model.solve(pg,q,multiplier,source_scale=scale)
            v=model.local_statistics(raw)
            rating=1250.*derating*min(v[2:5])
            apparent=np.hypot(pg,q)
            requested_over=apparent-rating
            actual=raw
            for _ in range(16):
                vused=model.local_statistics(actual)
                qcap=np.sqrt(max(0.,(1250.*derating*min(vused[2:5]))**2-pg**2))
                next_q=np.clip(d["q"][t],-qcap,qcap)
                if abs(next_q-q)<1.e-5:
                    break
                q=next_q
                actual=model.solve(pg,q,multiplier,actual.v,scale)
            output=model.local_statistics(actual)
            bus=BusModel(pp,battery*1000.)
            margin=min(bus.nodal(f)[1] for f in np.geomspace(.2,300.,22))
            cap=1250.*derating*min(output[2:5])
            rows.append(dict(method=m,sample=iid,slot=t,background=multiplier,source_pu=scale,
                             ambient_C=thermal_ambient,derating=derating,active_kW=pg,
                             requested_Q_kvar=d["q"][t],delivered_Q_kvar=q,requested_excess_kVA=requested_over,
                             above_current_before=bool(requested_over>.001),
                             above_current_after=bool(np.hypot(pg,q)>cap+.001),
                             minimum_pu=output[0],maximum_pu=output[1],unbalance_pct=output[5],
                             below_voltage=bool(output[0]<.95),above_voltage=bool(output[1]>1.05),
                             winding_rms_A=amps.max(),decay_per_s=bus.alpha,return_distance=margin,
                             kcl_A=output[6],wall_ms=1000.*(perf_counter()-start)))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/filename,index=False)
    return out


def temp_guess(ambient, base_temperature):
    # Baseline four-winding temperature offsets are transported to the independent
    # ambient scenario; this embedded instantaneous loss proxy has no fault-duration claim.
    return ambient+(np.asarray(base_temperature)-38.)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["smart","intervals","pressure","all"])
    opt=p.parse_args()
    with threadpool_limits(1):
        if opt.stage in ("smart","all"):smart_day()
        if opt.stage in ("intervals","all"):q_interval_day()
        if opt.stage in ("pressure","all"):
            print(severity_study().groupby("method")[["above_current_before","above_current_after","below_voltage"]].sum())
