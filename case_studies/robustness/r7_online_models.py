"""Exact reuse of invariant job constraints and batched AC sweeps for the dated R7 trial."""
import numpy as np
from numba import njit
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
from dispatch import assignment,profiles
from inputs import DT
from network import case33_cached


class JobTemplate:
    """Only released job choices enter the online MILP. Fixed work stays in every row."""
    def __init__(self,method,plan,mutable,inputs):
        opts,base_cost,A,rows,bounds,self.options=assignment(method,starting_plan=plan,movable_jobs=mutable,
            price_override=np.zeros(288),budget_s=24.,return_model=True)
        self.choices=np.array(opts);self.n=len(opts);self.base=base_cost
        self.certified_start=method in ("M3","M4")
        self.mat=A;self.lo=np.array(rows.l);self.hi=np.array(rows.h);self.bounds=bounds
        jobs,_,_,active=inputs;shape=[profiles(j)[0] for j in jobs.itertuples()]
        rr=[];cc=[];vv=[]
        for i,(j,p,start) in enumerate(self.choices):
            weights=shape[j]*(active[p]*jobs.nodes.iat[j])*DT/1000.
            rr.extend([i]*len(weights));cc.extend(range(start,start+len(weights)));vv.extend(weights)
        self.tariff=coo_matrix((vv,(rr,cc)),shape=(len(base_cost),288)).tocsr()
        keep=np.bincount(self.choices[:,0])[self.choices[:,0]]>1
        fixed=np.zeros(len(base_cost));fixed[:self.n]=~keep
        base=A@fixed
        tail=A[:,self.n:].tocoo()
        if np.any(tail.data>=0) or np.bincount(tail.row).max()>1:raise ArithmeticError("Unsupported job epigraph")
        variable_rows=A[:,:self.n][:,keep].getnnz(axis=1)>0
        free_tail=A[variable_rows,self.n:].getnnz(axis=0)>0
        floor=np.zeros(len(free_tail))
        np.maximum.at(floor,tail.col,(base[tail.row]-self.hi[tail.row])/(-tail.data))
        fixed[self.n:]=np.where(free_tail,0.,floor)
        self.seed=np.zeros(len(base_cost))
        j,p,s=self.choices.T
        self.seed[:self.n]=(p==plan[j,1]) & (s==plan[j,2])
        use=A@self.seed
        np.maximum.at(self.seed[self.n:],tail.col,(use[tail.row]-self.hi[tail.row])/(-tail.data))
        use=A@self.seed
        self.seed_feasible=bool(np.all((use>=self.lo-1e-8)&(use<=self.hi+1e-8)))
        self.fixed=fixed;self.keep=np.r_[keep,free_tail];base=A@fixed
        reduced=A[:,self.keep]
        used=reduced.getnnz(axis=1)>0
        if np.any((base[~used]<self.lo[~used]-1e-8)|(base[~used]>self.hi[~used]+1e-8)):
            raise ArithmeticError("Fixed work violates a retained constraint")
        self.constraint=LinearConstraint(reduced[used,:],self.lo[used]-base[used],self.hi[used]-base[used])
        self.reduced_bounds=Bounds(bounds.lb[self.keep],bounds.ub[self.keep])
        self.integer=(np.arange(len(base_cost))<self.n)[self.keep]
        self.gap=None

    def solve(self,price):
        cost=self.base+self.tariff@price
        if self.certified_start and self.seed_feasible:
            relaxation=milp(cost[self.keep],bounds=self.reduced_bounds,constraints=self.constraint,
                            options={"threads":1,"time_limit":self.options["time_limit"]})
            if relaxation.success:
                bound=float(relaxation.fun+cost@self.fixed)
                upper=float(cost@self.seed)
                self.gap=max(0.,upper-bound)/max(abs(upper),1e-12)
                if self.gap<=self.options["mip_rel_gap"]:
                    chosen=self.choices[self.seed[:self.n]>.5]
                    return chosen[np.argsort(chosen[:,0])]
        ans=milp(cost[self.keep],integrality=self.integer,bounds=self.reduced_bounds,
                 constraints=self.constraint,options=self.options)
        if ans.x is None or ans.mip_dual_bound is None:raise ArithmeticError("No bounded job solution")
        x=self.fixed.copy();x[self.keep]=ans.x
        upper=cost@x;lower=ans.mip_dual_bound+cost@self.fixed
        self.gap=max(0.,upper-lower)/max(abs(upper),1e-12)
        lhs=self.mat@x
        if (np.any(lhs<self.lo-1e-6) or np.any(lhs>self.hi+1e-6) or
                np.max(abs(x[:self.n]-np.rint(x[:self.n])))>1e-6 or self.gap>.0140001):
            raise ArithmeticError("Released-job solution does not meet the original full model and gap")
        result=self.choices[x[:self.n]>.5]
        return result[np.argsort(result[:,0])]


class RecoveryFloors:
    """Map aggregate surviving seats and integer checkpoint debt to exact kernel ordinates."""
    def __init__(self):
        from recovery import kernel,EMAX
        tables=[kernel(cap)[0,:,:,0] for cap in range(11)]
        largest=max(0,max(int(t.max()) for t in tables))
        self.bounds=np.full((len(tables),largest+1),np.nan)
        self.hot=np.full(self.bounds.shape,-1,dtype=int)
        for cap,t in enumerate(tables):
            for need in range(largest+1):
                heats=np.flatnonzero(t[EMAX]>=need)
                if len(heats):
                    h=heats[-1]
                    self.bounds[cap,need]=72.+1.5*np.flatnonzero(t[:,h]>=need)[0]+1e-6
                    self.hot[cap,need]=h

    def evaluate(self,day,arrivals):
        seats=day["seats"]
        cap=np.clip((48-seats.sum(axis=1,keepdims=True)+seats)//2,0,10).astype(int)
        debt=np.ceil(arrivals+.25*(seats-arrivals+day["pending"].astype(int))).astype(int)
        if debt.min()<0 or debt.max()>=self.bounds.shape[1]:
            raise ValueError("Debt outside the backward value function")
        floor=self.bounds[cap,debt]
        if not np.isfinite(floor).all():raise ValueError("No admitted fault successor")
        return floor,self.hot[cap,debt]


@njit(cache=True)
def electrical_sweep(bp,bq,p,q,node,bus,parent,child,z,source_pu=1.04):
    n=len(bp);nb=len(bus)
    voltage=np.empty((n,nb)); amps=np.empty((n,len(z))); copper=np.empty(n)
    for t in range(n):
        demand=(bp[t]*bus[:,2]+1j*bq[t]*bus[:,3])/10000.
        demand[node-1]+=(p[t]-1j*q[t])/10000.
        v=np.full(nb,source_pu+0j);updated=v.copy()
        for _ in range(80):
            cur=np.conj(demand/v)
            for k in range(len(z)-1,-1,-1):cur[parent[k]]+=cur[child[k]]
            for k in range(len(z)):updated[child[k]]=updated[parent[k]]-z[k]*cur[child[k]]
            err=np.max(np.abs(updated-v));v[:]=updated
            if err<5e-12:break
        if err>=5e-12:raise ArithmeticError("AC sweep did not converge")
        voltage[t]=np.abs(v)
        flow=np.abs(cur[child]);amps[t]=flow*10000./(np.sqrt(3.)*12.66)
        copper[t]=10000.*np.sum(flow**2*z.real)
        if abs(10000.*(v[0]*np.conj(cur[0])).real-10000.*demand.real.sum()-copper[t])>4e-7:
            raise ArithmeticError("Unbalanced feeder power")
    return voltage,amps,copper


def radial(bq,bp,p,q,node,source_pu=1.04):
    bus,branch=case33_cached
    parent=branch[:,0].astype(np.int64)-1;child=branch[:,1].astype(np.int64)-1
    z=(branch[:,2]+1j*branch[:,3])/(12.66**2/10)
    return electrical_sweep(bp,bq,p,q,node,bus,parent,child,z,source_pu)
