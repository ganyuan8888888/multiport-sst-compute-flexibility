"""Local remainder certification, sectional covering and causal finite-scenario separation."""
from itertools import product
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from electrical import B,VDC,FS,CELLS,terminal,flow_phi
from sampled_ports import port_derivatives
from partition_benchmark import CertificateTree
from region_certificate import Tile,external_state,evaluate
from support_certification import CartesianUnion,PointReplay
from rack_transfer import rack_loads,TransferEquipment,policy_set
from inputs import OUT


def remainder_trial(tag="M4",prefix=""):
    d=np.load(OUT/f"day_{tag}.npz")
    phases=np.asarray(d["phase"])[[48,96,168,216]]
    if phases.shape[1]!=4:raise ValueError("Four bridge phases required.")
    weights=abs(CELLS*B*VDC**2/(2*np.pi*FS))
    np.fill_diagonal(weights,0.)
    u=qmc.Sobol(3,scramble=True,seed=8457).random_base2(7)*2-1.
    corners=np.array(list(product((-1.,1.),repeat=3)))
    directions=np.vstack((corners,u))
    table=[]
    h=np.r_[0.,.85,1.,.72]
    for slot,phase in zip((48,96,168,216),phases):
        full=terminal(phase)*CELLS
        curr,j,_=port_derivatives(phase[1:],np.full(3,VDC))
        g=VDC*j
        for rad in np.geomspace(.00013,.062,33):
            half=h*rad
            # Scalar x(1-|x|/π) has a globally Lipschitz derivative 2/π on the branch.
            # Each directed phase difference has interval radius h_i+h_j.
            bound=(weights*((half[:,None]+half[None,:])**2)/np.pi).sum(axis=1)[1:]
            dz=directions*half[None,1:]
            pp=np.array([-terminal(phase+np.r_[0.,v])[1:]*CELLS for v in dz])
            rem=pp-(VDC*curr+(g@dz.T).T)
            actual=abs(rem).max(axis=0)
            if np.any(actual>bound+1.e-6):
                raise ArithmeticError("Actual power transfer escaped the Taylor enclosure.")
            for i in range(3):
                table.append((slot,rad,i+1,actual[i],bound[i],len(directions)))
    pd.DataFrame(table,columns=["slot","radius_rad","port","actual_W","bound_W","directions"]).to_csv(OUT/(prefix+"taylor_enclosure_trials.csv"),index=False)


def partition_evolution():
    state=external_state("M4",168,False)
    root=Tile(np.array([-40e3,-40e3,-1050e3]),np.array([470e3,470e3,1200e3]))
    tree=CertificateTree(root,state)
    # Same conditional ray starting point and angle grid at every refinement level.
    center=np.r_[155e3,145e3,0.]
    angles=np.linspace(0,2*np.pi,48,endpoint=False)
    directions=np.stack([np.cos(angles),np.sin(angles),np.zeros_like(angles)],axis=1)
    gaps=[]
    # Choose the search extent only from the numerical test box.
    extent=[]
    evaluator=PointReplay(state)
    for direc in directions:
        nz=abs(direc)>1.e-13
        dist=np.where(direc[nz]>0,(root.high[nz]-center[nz])/direc[nz],(root.low[nz]-center[nz])/direc[nz]).min()
        extent.append(dist)
        def inside(r):
            p=center+direc*r
            g,qcap,_,_=evaluator.quantities(p[0],p[1])
            return min(np.min(g),qcap-abs(p[2]))>=0.
        samples=np.linspace(0,dist,33)
        accept=[inside(v) for v in samples]
        if not accept[0]:raise ArithmeticError("Ray origin is infeasible.")
        if all(accept):gaps.append(dist);continue
        neg=np.flatnonzero(~np.asarray(accept))[0]
        lo=samples[neg-1];hi=samples[neg]
        for _ in range(23):
            mid=(lo+hi)*.5
            if inside(mid):lo=mid
            else:hi=mid
        gaps.append(lo)
    ray_rows=[]
    facets=[]
    categories=[]
    for depth in range(14):
        reasons={}
        # Save the terminal disposition of each still-open tile. refiner is called once.
        unresolved=[]
        for tile in tree.open:
            result=evaluate(tile,state)
            reasons[result["reason"]]=reasons.get(result["reason"],0)+1
            if not result["accepted"]:unresolved.append(tile)
        start=perf_counter()
        tree.refine(depth)
        finest=tree.layers[depth]
        step_time=perf_counter()-start
        for name,amount in reasons.items():
            categories.append((depth,name,amount,len(unresolved),finest["physical_boxes_evaluated"]))
        accepted=tree.accepted
        if accepted:
            union=CartesianUnion(np.array([v.low for v,_ in accepted]),np.array([v.high for v,_ in accepted]))
        else:
            union=CartesianUnion(np.zeros((0,3)),np.zeros((0,3)))
        tic=perf_counter()
        all_rays=[]
        for direc,max_dist in zip(directions,extent):
            sect=union.radial_intervals(center,direc,max_dist)
            length=sect[0][1] if sect and sect[0][0]<1.e-6 else 0.
            all_rays.append(length)
        elapsed_us=(perf_counter()-tic)*1.e6/len(directions)
        for k,(target,computed) in enumerate(zip(gaps,all_rays)):
            if computed>target+2.:
                raise ArithmeticError("Certified continuous ray escaped the pointwise envelope.")
            ray_rows.append((depth,np.rad2deg(angles[k]),computed/1000.,target/1000.,(target-computed)/1000.,
                             finest["fraction"],step_time,elapsed_us))
        if depth in (5,8,10,13):
            for cat,leaves in ((1,[t for t,_ in accepted]),(0,unresolved)):
                for cell in leaves:
                    if cell.low[2]<=0<cell.high[2]:
                        facets.append((depth,cat,cell.depth,cell.low[0]/1000.,cell.high[0]/1000.,cell.low[1]/1000.,cell.high[1]/1000.))
    pd.DataFrame(ray_rows,columns=["depth","angle","inner_kW","reference_kW","difference_kW","volume","offline_s","ray_query_us"]).to_csv(OUT/"layer_direction_error.csv",index=False)
    pd.DataFrame(facets,columns=["layer","accepted","cell_depth","Amin","Amax","Bmin","Bmax"]).to_csv(OUT/"partition_visible_leaves.csv",index=False)
    pd.DataFrame(categories,columns=["depth","criterion","boxes","unproved","total_evaluated"]).to_csv(OUT/"partition_disposition.csv",index=False)


class FiniteRackSeparation:
    def __init__(self,slot=168,arm_budget=8,tag="M4",event_start=False):
        kw,activity,members,day=rack_loads(tag)
        self.times=[48,96,144,168,216,252]
        self.setup=TransferEquipment()
        p=[];labels=[]
        price=np.load(OUT/"day_input.npz")["price"]
        for t in self.times:
            for fault in range(3):
                for severity in (.85,1.15,1.40):
                    prior=t-1 if event_start else t
                    penalty,decision,retained,routes=policy_set(self.setup,fault,kw[t],day["energy"][prior],
                        day["Tj"][prior],1+activity[t,fault],severity)
                    p.append(penalty)
                    labels.append((t,fault,severity))
        self.labels=labels
        self.masks=np.asarray(list(product(range(16),repeat=3)),dtype=int)
        bitcount=np.array([bin(v).count("1") for v in range(16)])
        count=bitcount[self.masks].sum(axis=1)
        sel=(count<=arm_budget)
        self.masks=self.masks[sel];self.count=count[sel]
        self.loss=np.array([penalty[self.masks[:,item[1]]] for penalty,item in zip(p,labels)]).T
        # Standby charge for a common 24 h fixed policy on the six candidate windows.
        # A unit lost-service second has design value 0.002 USD, as in the master.
        self.base=self.count*self.setup.armed_standby_w/1e6*sum(price[self.times])/12
        self.loss*=.002
        self.exact=np.min(self.base+self.loss.max(axis=1))

    def solve(self,scenario_ids=None,policy_ids=None):
        scenarios=np.arange(len(self.labels)) if scenario_ids is None else np.asarray(scenario_ids)
        policies=np.arange(len(self.base)) if policy_ids is None else np.asarray(policy_ids)
        c=self.loss[np.ix_(policies,scenarios)]
        base=self.base[policies]
        active=[0]
        rows=[]
        upper=np.inf
        lower=-np.inf
        for k in range(len(scenarios)+1):
            tic=perf_counter()
            relaxed=base+c[:,active].max(axis=1)
            best=int(np.argmin(relaxed))
            lower=float(relaxed[best])
            worst=int(c[best].argmax())
            complete=base[best]+c[best,worst]
            upper=min(upper,complete)
            v=float(c[best,worst]-c[best,active].max())
            if upper<lower-1.e-10:
                raise ArithmeticError("Finite-scenario lower and upper bounds crossed.")
            rows.append((k+1,len(active),lower,upper,v,(upper-lower)/max(upper,1e-12),int(scenarios[worst]),
                         len(policies),len(scenarios),1000*(perf_counter()-tic)))
            if upper-lower<1.e-10:break
            if worst in active:raise ArithmeticError("Scenario separation stalled with a positive bound gap.")
            active.append(worst)
        ref=float((base+c.max(axis=1)).min())
        if abs(upper-ref)>1.e-9 or abs(lower-ref)>1.e-9:
            raise ArithmeticError("Separated master differs from exhaustive recourse enumeration.")
        return rows


def separation_study(tag="M4",prefix="",event_start=False):
    solver=FiniteRackSeparation(tag=tag,event_start=event_start)
    columns=["iteration","active","lower_USD","upper_USD","violation_USD","gap","worst_scenario","policies","scenarios","master_ms"]
    pd.DataFrame(solver.solve(),columns=columns).to_csv(OUT/(prefix+"finite_minmax_bounds.csv"),index=False)
    rows=[]
    for ports in (1,2,3):
        p_ix=[j for j,row in enumerate(solver.masks) if not np.any(row[ports:])]
        sc=[i for i,(t,f,a) in enumerate(solver.labels) if f<ports]
        for n in sorted(set([3,min(6,len(sc)),min(12,len(sc)),len(sc)])):
            ix=np.array(sc)[np.linspace(0,len(sc)-1,n,dtype=int)]
            times=[]
            for _ in range(9):
                started=perf_counter()
                result=solver.solve(ix,p_ix)
                times.append((perf_counter()-started)*1000)
            rows.append((ports,len(p_ix),n,len(result),np.median(times),np.quantile(times,.95),result[-1][3]))
    pd.DataFrame(rows,columns=["contingency_ports","policies","scenarios","iterations","online_median_ms","online_p95_ms","optimum_USD"]).to_csv(OUT/(prefix+"finite_minmax_scaling.csv"),index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        remainder_trial()
        separation_study()
        partition_evolution()
