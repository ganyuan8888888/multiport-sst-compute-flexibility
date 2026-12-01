"""Cost bound and an executable competing plan inside the deployed two-witness library.

Every admissible start and port for every gang is available. At each time all nine
power / occupancy / rollback entries must equal the same admitted witness. Relaxing
wear and standby cost to zero gives a daily-cost lower bound for this library.
"""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp
from threadpoolctl import threadpool_limits
from certified_job_dispatch import GangCatalog,DesignMatrix
from dispatch import replay_day
from electrical import device,R_WIND,CELLS
from inputs import OUT,DT
from recovery import snapshot,kernel

def run():
    a=np.load(OUT/"assign_M4.npz")["plan"];catalog=GangCatalog(a)
    methods=["M4","M4cert"];states=[dict(np.load(OUT/f"day_{m}.npz")) for m in methods]
    base,other=states;n=len(base["pg"]);delta={}
    for v in ("load","seats","pending"):delta[v]=other[v]-base[v]
    for k in ("battery","energy"):
        if np.max(abs(base[k]-other[k]))>1e-7:raise ArithmeticError("Different storage")
    prices=catalog.price
    # A negative purchase price reverses the direction of the cost bound.
    # Use the device-enclosure upper temperature, including the entering state.
    peak=pd.read_csv(OUT/"joint_library_members.csv").upper_peak_junction_C.to_numpy()
    limit=np.maximum(peak,np.r_[38.,peak[:-1]])
    def cost_bounding_import(d):
        theta=np.where(prices>=0.,38.,limit)[:,None]
        return (d["load"]-d["battery"]).sum(1)+CELLS*(4*device(d["rms"],theta)+R_WIND*d["rms"]**2).sum(1)/1000.
    p0,p1=map(cost_bounding_import,states);N=len(catalog.choices);qidx=N+np.arange(n)
    matrix=DesignMatrix()
    objective=np.zeros(N+n)
    for c in catalog.choices:
        j=catalog.jobs.iloc[c.job]
        objective[c.index]=.005*j.nodes*(c.start-j.release)+.032*j.nodes*(c.port!=j.home)
    objective[qidx]=DT*(p1-p0)*prices/1000.
    constant=np.dot(p0,prices)*DT/1000.+.012*abs(base["battery"]).sum()*DT
    for choices in catalog.by_job:matrix.constrain([(x,1.) for x in choices],1.,1.,"one gang")
    temperature=pd.read_csv(OUT/"joint_library_members.csv").upper_peak_junction_C.to_numpy()
    for t in range(n):
        for port in range(3):
            target=base["load"][t,port]-catalog.base_load[t,port]
            matrix.constrain([*catalog.watts[t][port],(qidx[t],-delta["load"][t,port])],target,target,"power witness")
            count=base["seats"][t,port]-catalog.bg_work[t,port]
            matrix.constrain([*catalog.seats[t][port],(qidx[t],-delta["seats"][t,port])],count,count,"occupancy witness")
            debt=.25*(count+base["pending"][t,port])
            diff=.25*(delta["seats"][t,port]+delta["pending"][t,port])
            matrix.constrain([*catalog.debt[t][port],(qidx[t],-diff)],debt,debt,"checkpoint witness")
        worst_heat=max(temperature[t],temperature[t-1] if t else 38.)
        for j,d in enumerate(states):
            for port in range(3):
                cap,e,h,due=snapshot(port,d["seats"][t],d["energy"][t],np.full(3,worst_heat),d["pending"][t,port],catalog.bg_work[t])
                if kernel(cap)[0,e,h,0]<due:
                    matrix.constrain([(qidx[t],1.)],1-j,1-j,"inverse recovery");break
    mat,lo,hi=matrix.finalize(N+n)
    res=milp(objective,integrality=np.ones(N+n),bounds=Bounds(0.,1.),
             constraints=LinearConstraint(mat,lo,hi),options={"time_limit":90.,"mip_rel_gap":1e-7,"threads":1,"random_seed":1130})
    if res.x is None:raise ArithmeticError(res.message)
    ids=np.flatnonzero(res.x[:N]>.5);choice=res.x[qidx]>.5
    plan,load,seats,pending,*_=catalog.decode(ids)
    for result,key in ((load,"load"),(seats,"seats"),(pending,"pending")):
        if not np.allclose(result,np.where(choice[:,None],other[key],base[key]),atol=1e-7):raise ArithmeticError("Certificate membership")
    with TemporaryDirectory() as td:
        replay=replay_day("M4",np.array(plan),(base["battery"],base["energy"]),other["q"],Path(td)/"witness.npz")
    standby=pd.read_csv(OUT/"coordinated_release_accounts.csv").standby_USD.sum()
    actual=float(replay["fees"].sum()+standby)
    bound=float(constant+res.mip_dual_bound);printed_cost=[]
    for m in ("M1","M2","M3","M4ramp14"):
        d=np.load(OUT/f"day_{m}.npz");fee=d["fees"].sum()+(standby if m=="M4ramp14" else 0.)
        printed_cost.append((m,fee,bound,actual,actual-fee,np.percentile(abs(np.diff(replay["pg"])),95),
                             len(plan),N,int(np.any(np.asarray(plan)!=a,axis=1).sum()),res.mip_gap))
    if actual<bound-1.e-6:raise ArithmeticError("Executable costs below the certified lower bound")
    pd.DataFrame(printed_cost,columns="compared_to formal_daily_USD library_cost_lower_USD feasible_witness_USD witness_minus_formal_USD witness_ramp_P95_kW jobs possible_placements changed_jobs solver_relative_gap".split()).to_csv(OUT/"economic_library_bound.csv",index=False)
    np.savez_compressed(OUT/"economic_library_witness.npz",jobs=plan,cells=choice,fees=replay["fees"],pg=replay["pg"])
    print("Daily cost of any plan in the library >=",bound,"USD; executable cost",actual,"USD",flush=True)

if __name__=="__main__":
    with threadpool_limits(1):run()
