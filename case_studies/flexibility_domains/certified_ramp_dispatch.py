"""Reconcile the certified integer decision with the storage controller's original ramp price.

Each 5-min vector of load, occupied seats and outstanding checkpoint work must equal
one of two already admitted vectors. Common transition bounds and fixed storage/Q
allow switching between these witnesses. All prices come from the existing dispatch.
"""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp
from threadpoolctl import threadpool_limits
from certified_job_dispatch import GangCatalog,DesignMatrix
from inputs import OUT,NT
from dispatch import replay_day
from recovery import snapshot,kernel
from commutation_losses import one_day

def contributions(choice,steps):
    v=np.zeros((steps,3,3))
    section=v[choice.start:choice.end,choice.port]
    section[:,0]=choice.duty
    section[:,1]=choice.servers
    section[:,2]=choice.rollback
    return v

def run():
    a=np.load(OUT/"assign_M4.npz")["plan"]
    b=np.load(OUT/"admitted_jobs_union.npz")["plan"]
    catalog=GangCatalog(a)
    lookup={(c.job,c.port,c.start):c for c in catalog.choices}
    current=np.load(OUT/"day_M4.npz")
    certified=np.load(OUT/"day_M4cert.npz")
    status=pd.read_csv(OUT/"joint_library_members.csv").sort_values("slot")
    if not np.allclose(current["battery"],certified["battery"]) or not np.allclose(current["energy"],certified["energy"]):
        raise ValueError("The two admitted workpoint witnesses must have the same storage actions")
    changed=np.flatnonzero(np.any(a!=b,axis=1))
    updates=[];cost=[];base_cost=sum(lookup[tuple(q)].cost for q in a)
    for job in changed:
        c0,c1=lookup[tuple(a[job])],lookup[tuple(b[job])]
        updates.append(contributions(c1,NT)-contributions(c0,NT));cost.append(c1.cost-c0.cost)
    changes=np.asarray(updates)
    m=len(changed);cells=m+np.arange(NT);ramp=m+NT+np.arange(NT-1)
    count=m+2*NT-1;upper=np.r_[np.ones(m+NT),np.full(NT-1,np.inf)];bounds=Bounds(np.zeros(count),upper)
    integer=np.r_[np.ones(m+NT),np.zeros(NT-1)]
    matrix=DesignMatrix()
    # Co-locate all three port powers, seats, and unsaved work in the same certified witness.
    total=changes.sum(axis=0)
    for t,p,feature in np.argwhere(np.any(changes!=0.,axis=0)):
        coeff=changes[:,t,p,feature]
        matrix.constrain([*zip(np.flatnonzero(coeff),coeff[coeff!=0]),(cells[t],-total[t,p,feature])],0.,0.,"same admitted state")
    models=[current,certified]
    heat=status.upper_peak_junction_C.to_numpy()
    danger=np.maximum(heat,np.r_[38.,heat[:-1]])
    reserve=np.load(OUT/"day_input.npz")["inference"]
    state_slack=np.zeros((NT,2),int)
    for t in range(NT):
        for k,d in enumerate(models):
            temp=np.full(3,danger[t])
            slack=[]
            for port in range(3):
                cap,e,h,debt=snapshot(port,d["seats"][t],d["energy"][t],temp,d["pending"][t,port],reserve[t])
                slack.append(int(kernel(cap)[0,e,h,0])-debt)
            state_slack[t,k]=min(slack)
            if min(slack)<0:matrix.constrain([(cells[t],1)],1-k,1-k,"no viable fallback")
    p0=current["pg"];diff=certified["pg"]-p0
    for t,j in enumerate(ramp,1):
        v=p0[t]-p0[t-1]
        for sign in (-1.,1.):
            matrix.constrain([(cells[t],sign*diff[t]),(cells[t-1],-sign*diff[t-1]),(j,-1.)],-np.inf,-sign*v,"adjacent import change")
    A,lo,hi=matrix.finalize(count);result=[]
    for price in (0.,.007,.014,.028):
        obj=np.r_[cost,np.zeros(NT),np.full(NT-1,price)]
        clock=perf_counter()
        solve=milp(obj,integrality=integer,bounds=bounds,constraints=LinearConstraint(A,lo,hi),
                   options={"mip_rel_gap":1.e-6,"time_limit":45.,"threads":1,"random_seed":1130})
        if solve.x is None:raise ArithmeticError(solve.message)
        taken=solve.x[:m]>.5;choose=solve.x[cells]>.5
        plan=a.copy();sel=changed[taken];plan[sel]=b[sel]
        dec=catalog.decode([lookup[tuple(q)].index for q in plan])
        for k,field in enumerate(("load","seats","pending"),1):
            expected=np.where(choose[:,None],certified[field],current[field])
            if not np.allclose(dec[k],expected,atol=1e-8,rtol=0):raise ArithmeticError("Cell witness lost: "+field)
        seconds=perf_counter()-clock
        label="M4ramp"+str(int(1000*price)).zfill(2)
        recomputed=replay_day("M4",plan,(current["battery"],current["energy"]),certified["q"],OUT/f"day_{label}.npz")
        pg=recomputed["pg"];estimate=p0+diff*choose;v=recomputed["v"][:,1:]
        if np.max(abs(pg-estimate))>1.:raise ArithmeticError("Transient thermal losses exceed the import proxy tolerance")
        np.savez_compressed(OUT/f"assign_{label}.npz",plan=plan,objective=float(base_cost+solve.fun),solver_gap=solve.mip_gap,seconds=seconds)
        one_day(label)
        chip=np.load(OUT/f"device_mission_{label}.npz")
        result.append(dict(ramp_price_USD_per_kW=price,method=label,jobs=len(plan),changed=len(sel),
          projected_objective_USD=base_cost+solve.fun,solver_gap=solve.mip_gap,seconds=seconds,
          cost_excluding_standby_USD=recomputed["fees"].sum(),procurement_USD=recomputed["fees"][0],
          ramp_P95_kW=np.percentile(abs(np.diff(pg)),95),total_variation_kW=abs(np.diff(pg)).sum(),
          import_proxy_max_error_kW=max(abs(pg-estimate)),vmin=v.min(),vmax=v.max(),
          voltage_bad_min=5*((v<.95)|(v>1.05)).any(1).sum(),damage_index=chip["damage_index"].sum(),
          peak_junction_C=chip["Tj"].max(),minimum_decay_s=np.min(recomputed["alpha"]),maximum_rms_A=np.max(recomputed["rms"]),
          minimum_recovery_margin=state_slack[np.arange(NT),choose.astype(int)].min()))
        print(label,result[-1],flush=True)
    pd.DataFrame(result).to_csv(OUT/"certified_ramp_frontier.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
