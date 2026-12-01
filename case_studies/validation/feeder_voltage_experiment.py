"""Matched closed-loop voltage recourse on the original feeder, with energy-neutral alternative dispatches."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dispatch import energy_dispatch
from electrical import electrical_input, R_WIND, CELLS, BusModel
from thermal import mission
from inputs import OUT,DT
from network import background,sweep

METHODS=("M1","M2","M3","M4")
def voltages(p,q,bg,node,source):
    return sweep(bg,p,q,node,vsub=source)[0]

def saturation(p,request,bg,node,source):
    q=request.copy()
    for _ in range(32):
        v=voltages(p,q,bg,node,source)
        cap=np.sqrt(np.maximum(0.,(1250.*v[:,node-1])**2-p**2))
        nxt=np.clip(request,-cap,cap)
        if max(abs(nxt-q))<5.e-8:return q
        q=nxt
    raise ArithmeticError("Current-limited AC equilibrium did not converge")

def voltage_feedback(p,native,bg,node,source):
    # The closest admissible Q is selected when possible. An exhausted actuator
    # balances lower and upper voltage violations on all 32 load buses.
    lo=saturation(p,np.full(len(p),-1600.),bg,node,source);hi=saturation(p,-np.full(len(p),-1600.),bg,node,source)
    def dev(q):
        v=voltages(p,q,bg,node,source)[:,1:]
        return np.maximum(0.,.95-v.min(1)),np.maximum(0.,v.max(1)-1.05)
    a,b=lo.copy(),hi.copy()
    for _ in range(24):
        mid=(a+b)/2.;under,_=dev(mid)
        a=np.where(under>0,mid,a);b=np.where(under>0,b,mid)
    low=b
    a,b=lo.copy(),hi.copy()
    for _ in range(24):
        mid=(a+b)/2.;_,over=dev(mid)
        a=np.where(over>0,a,mid);b=np.where(over>0,mid,b)
    high=a
    q=np.clip(native,low,high)
    # At an empty interval give the largest permissible support to the limiting side.
    a,b=lo.copy(),hi.copy()
    for _ in range(24):
        mid=(a+b)/2.;under,over=dev(mid);wants=under>over
        a=np.where(wants,mid,a);b=np.where(wants,b,mid)
    return np.where(low>high,(a+b)/2,q)

def replay_power(d,bat):
    rms=np.array([electrical_input(net*1000.)[1] for net in d["load"]-bat])
    tj,chip,damage,_,_=mission(rms)
    pg=(d["load"]-bat).sum(1)+CELLS*(4.*chip+R_WIND*rms**2).sum(1)/1000.
    alpha=np.array([BusModel(p*1000.,b*1000.).alpha for p,b in zip(d["load"],bat)])
    safe=tj.max()<=88 and np.all(rms<=np.array([38.,28.,28.,28.])) and alpha.min()>0.
    return pg,safe,alpha.min(),tj.max()

def run(methods=METHODS,prefix=""):
    deployed=bool(prefix)
    source=1.02;bg=background();rates=np.load(OUT/"day_input.npz")["price"]
    negative=abs(rates-np.median(rates)).max()
    signal=bg-bg.min();signal/=signal.max()
    # Grid loading is available to all methods from the same day-ahead trace.
    # This finite sensitivity design retains the recorded schedule as a candidate.
    ledger=[];decisions=[];response=[]
    for m in methods:
        policy="M4" if deployed else m
        d=np.load(OUT/f"day_{m}.npz");node=int(d["node"]);choose=[]
        for weight in (0.,1.,2.):
            bat,e=(d["battery"],d["energy"]) if weight==0 else energy_dispatch(d["load"],rates+weight*negative*signal,policy)
            if max(abs(e[-1]-100.))>1e-5 or np.min(e)<(43. if policy=="M4" else 28.)-1e-6 or abs(bat).max()>100.0001:
                raise ArithmeticError("Alternative dispatch fails terminal or power constraints")
            pg,valid,decay,peak=replay_power(d,bat)
            if not weight and max(abs(pg-d["pg"]))>2e-6:raise ArithmeticError("Native power accounting mismatch")
            q=voltage_feedback(pg,d["q"],bg,node,source)
            v,i,_=sweep(bg,pg,q,node,vsub=source);load_v=v[:,1:]
            if np.max(np.hypot(pg,q)-1250.*v[:,node-1])>.002:raise ArithmeticError("AC front-end capacity")
            under=np.maximum(.95-load_v.min(1),0.);over=np.maximum(load_v.max(1)-1.05,0.)
            violation=(under+over)>1.e-7
            bill=np.sum(pg*rates)*DT/1000.+.012*abs(bat).sum()*DT
            short=np.sum(under+over)*DT
            decisions.append((m,weight,valid,short,5*violation.sum(),load_v.min(),bill,decay,peak))
            if valid and i.max()<300.:
                choose.append(((short,bill),weight,pg,q,v,i,violation))
        _,weight,pg,q,v,i,viol=min(choose,key=lambda a:a[0])
        ix=np.arange(len(v));z=v[:,1:];worst=z.argmin(1)+1
        dvq=voltages(pg,q+1.,bg,node,source)-v
        dvp=voltages(pg+1.,q,bg,node,source)-v
        for t in ix:
            ledger.append(("Closed-loop",m,t,node,pg[t],q[t],z[t].min(),z[t].max(),max(abs(z[t]-1)),int(viol[t]),i[t].max(),weight))
            response.append((m,t,worst[t]+1,node,dvq[t,worst[t]],dvq[t,node-1],dvp[t,worst[t]],dvp[t,node-1]))
    pd.DataFrame(ledger,columns="case method slot node P_kW Q_delivered_kvar minimum_pu maximum_pu maximum_abs_dev_pu voltage_violation peak_line_A congestion_weight".split()).to_csv(OUT/(prefix+"regulated_feeder_mission.csv"),index=False)
    pd.DataFrame(decisions,columns="method congestion_weight admissible violation_puh violation_min vmin purchase_throughput_USD minimum_decay_s peak_junction_C".split()).to_csv(OUT/(prefix+"regulated_feeder_candidates.csv"),index=False)
    pd.DataFrame(response,columns="method slot limiting_bus connection_bus dv_limit_dq dv_pcc_dq dv_limit_dp dv_pcc_dp".split()).to_csv(OUT/(prefix+"feeder_voltage_sensitivity.csv"),index=False)
    if deployed:return
    # Extract every common P slice rather than choosing a favorable example.
    plane=np.load(OUT/"dispatch_release_plane.npz");rows=[]
    for x,p in enumerate(plane["p"]):
        for j,name in enumerate(plane["names"]):
            qs=plane["q"][plane["masks"][j,:,x]]
            rows.append((p,name,len(qs),qs.min() if len(qs) else np.nan,qs.max() if len(qs) else np.nan))
    pd.DataFrame(rows,columns="P_kW action feasible_Q_samples minimum_kvar maximum_kvar".split()).to_csv(OUT/"matched_p_reactive_support.csv",index=False)
    print(pd.DataFrame(decisions).to_string(index=False),flush=True)
if __name__=="__main__":
    with threadpool_limits(1):run()
