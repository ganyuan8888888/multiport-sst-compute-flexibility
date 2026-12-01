"""Feed certified electrical boxes directly into an integer gang-placement problem.

The uncertainty-independent day has one placement and one start for each job.
Recovery oracles inspect every possible failed port after a solve. If a schedule
violates an oracle, its exact finite capacity/debt disjunction is installed at
that slot and port and the master is re-solved. Reported bounds pertain to this
restricted master with fixed storage and reactive reserves and a move budget.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from dispatch import base,profiles
from electrical import BusModel,electrical_input
from inputs import OUT,NT,DT
from network import sweep,background
from recovery import kernel,snapshot
from thermal import mission


@dataclass(frozen=True)
class Choice:
    index: int
    job: int
    port: int
    start: int
    servers: int
    duty: np.ndarray
    rollback: np.ndarray
    cost: float
    changed: bool

    @property
    def end(self):
        return self.start+len(self.duty)


class DesignMatrix:
    def __init__(self):
        self.rows=[]
        self.cols=[]
        self.val=[]
        self.low=[]
        self.high=[]
        self.labels=[]

    def constrain(self,coefficients,lo,hi,name):
        if lo>hi+1.e-10:
            raise ValueError("A master row has an empty design interval.")
        r=len(self.low)
        for j,c in coefficients:
            if c:
                self.rows.append(r)
                self.cols.append(j)
                self.val.append(c)
        self.low.append(lo)
        self.high.append(hi)
        self.labels.append(name)

    def finalize(self,n):
        A=coo_matrix((self.val,(self.rows,self.cols)),shape=(len(self.low),n)).tocsr()
        A.sum_duplicates()
        return A,np.asarray(self.low),np.asarray(self.high)


class GangCatalog:
    def __init__(self,nominal):
        self.jobs,self.inp,self.idle,self.active=base()
        self.bg_work=self.inp["inference"]
        self.price=self.inp["price"]
        self.base_load=24*self.idle+self.bg_work*.86*self.active+np.array([12.,15.,12.])
        self.choices=[]
        self.by_job=[[] for _ in range(len(self.jobs))]
        self.seats=[[[] for p in range(3)] for t in range(NT)]
        self.watts=[[[] for p in range(3)] for t in range(NT)]
        self.debt=[[[] for p in range(3)] for t in range(NT)]
        self.initial=[]
        for j,entry in enumerate(self.jobs.itertuples()):
            duty,rollback=profiles(entry)
            nj,p0,s0=nominal[j]
            if nj!=j:
                raise ValueError("Nominal plan and cohort IDs are misaligned.")
            for p in range(3):
                for s in range(entry.release,min(NT-entry.duration,entry.release+entry.slack)+1):
                    v=len(self.choices)
                    usage=duty*entry.nodes*self.active[p]
                    bought=float(np.dot(self.price[s:s+entry.duration],usage)*DT/1000.)
                    delay=.005*(s-entry.release)*entry.nodes
                    movement=.032*(p!=entry.home)*entry.nodes
                    option=Choice(v,j,p,s,int(entry.nodes),usage,rollback*entry.nodes,
                                  bought+delay+movement,bool(p!=p0 or s!=s0))
                    self.choices.append(option)
                    self.by_job[j].append(v)
                    if not option.changed:
                        self.initial.append(v)
                    for k in range(entry.duration):
                        self.seats[s+k][p].append((v,entry.nodes))
                        self.watts[s+k][p].append((v,usage[k]))
                        self.debt[s+k][p].append((v,.25*(entry.nodes+option.rollback[k])))
        if len(self.initial)!=len(self.jobs):
            raise ArithmeticError("Missing baseline column for one or more cohorts.")

    def decode(self,columns):
        if len(columns)!=len(self.jobs):
            raise ArithmeticError("Incomplete job plan.")
        load=self.base_load.copy()
        seats=self.bg_work.copy()
        rollback=np.zeros_like(self.bg_work)
        served=0.
        plan=[]
        for v in columns:
            c=self.choices[v]
            span=slice(c.start,c.end)
            seats[span,c.port]+=c.servers
            load[span,c.port]+=c.duty
            rollback[span,c.port]+=c.rollback
            served+=c.servers*(c.end-c.start)
            plan.append((c.job,c.port,c.start))
        plan=sorted(plan)
        if [j for j,p,s in plan]!=list(range(len(self.jobs))):
            raise ArithmeticError("A job has been dispatched more than once.")
        if (seats>24).any() or abs(served-np.dot(self.jobs.nodes,self.jobs.duration))>1.e-7:
            raise ArithmeticError("Admitted integer work or server inventory was lost.")
        return np.asarray(plan),load,seats,rollback


@dataclass
class Feasibility:
    worst_service: int
    outside_cells: int
    maximum_excursion_kW: float
    violated: tuple


class RecoveryOracle:
    def __init__(self,table,catalog):
        self.table=table.sort_values("slot")
        self.g=catalog
        self.lower=self.table[[f"lower_{c}_kW" for c in "ABC"]].to_numpy()
        self.upper=self.table[[f"upper_{c}_kW" for c in "ABC"]].to_numpy()
        self.energy=self.table[[f"energy_{c}_kWh" for c in "ABC"]].to_numpy()
        self.temp=self.table[[f"terminal_{c}_temp_C" for c in "ABC"]].to_numpy()
        self.eh={}
        for t in range(NT):
            for p in range(3):
                z=snapshot(p,np.zeros(3),self.energy[t],self.temp[t])
                self.eh[t,p]=z[1:3]

    def install_load_rows(self,rows,objective):
        for t in range(NT):
            for p in range(3):
                lo=self.lower[t,p]-self.g.base_load[t,p]
                hi=self.upper[t,p]-self.g.base_load[t,p]
                rows.constrain(self.g.watts[t][p],lo-1e-8,hi+1e-8,"certified port load")

    def excursion(self,load):
        return np.maximum(self.lower-load,load-self.upper)

    def inspect(self,load,seats,rollback):
        excursion=self.excursion(load)
        outside=np.any(excursion>1.e-6,axis=1)
        worst=10**6
        violated=[]
        for t in range(NT):
            for port in range(3):
                c,e,h,debt=snapshot(port,seats[t],self.energy[t],self.temp[t],
                                    rollback[t,port],self.g.bg_work[t])
                margin=int(kernel(c)[0,e,h,0]-debt)
                if margin<0:violated.append((t,port))
                worst=min(worst,margin)
        return Feasibility(worst,int(outside.sum()),float(max(0.,excursion.max())),tuple(violated))

    def extend(self,mat,t,port,objective):
        e,h=self.eh[t,port]
        levels=[]
        for cap in range(11):
            debt=int(kernel(cap)[0,e,h,0])
            if debt>=0:
                levels.append((cap,debt))
        if not levels:
            raise ArithmeticError("No restoration action is possible even with zero pending training work.")
        cols=np.arange(len(objective),len(objective)+len(levels))
        objective.extend([0.]*len(cols))
        mat.constrain(zip(cols,np.ones(len(cols))),1,1,"select restoration capacity")
        good=[p for p in range(3) if p!=port]
        base_healthy=self.g.bg_work[t,good].sum()
        healthy=[]
        for p in good:healthy.extend(self.g.seats[t][p])
        # Pick any certified c whose healthy spare seats supply at least two
        # seats per service unit. Larger available capacity is always admissible.
        healthy.extend((j,2.*c) for j,(c,k) in zip(cols,levels))
        mat.constrain(healthy,-np.inf,48.-base_healthy,"healthy placement and capacity")
        affected=list(self.g.debt[t][port])
        affected.extend((j,-k) for j,(c,k) in zip(cols,levels))
        mat.constrain(affected,-np.inf,-self.g.bg_work[t,port],"rollback and recoverable debt")
        return cols,levels


@dataclass
class MasterResult:
    plan: np.ndarray
    selected: np.ndarray
    cost: float
    lower_bound: float
    gap: float
    elapsed_s: float
    placed_load: np.ndarray
    health: Feasibility
    iterations: int
    cut_count: int
    size: tuple
    status: str


def build_master(catalog,oracle,with_cells,budget):
    rows=DesignMatrix()
    for j,opts in enumerate(catalog.by_job):
        rows.constrain(((v,1.) for v in opts),1.,1.,"one gang placement")
    for t in range(NT):
        for p in range(3):
            rows.constrain(catalog.seats[t][p],-np.inf,24.-catalog.bg_work[t,p],"server occupancy")

    rows.constrain(((c.index,1.) for c in catalog.choices if c.changed),0.,budget,"changed job count")
    obj=[c.cost for c in catalog.choices]
    if with_cells:oracle.install_load_rows(rows,obj)
    return rows,obj


def solve_master(catalog,oracle,with_cells=True,move_budget=64,seconds=75.,require_successor=True):
    mat,obj=build_master(catalog,oracle,with_cells,move_budget)
    installed={}
    start=perf_counter()
    loops=0
    fallback=catalog.decode(catalog.initial)
    initial_check=oracle.inspect(*fallback[1:])
    if (require_successor and initial_check.violated) or (with_cells and initial_check.outside_cells):
        raise ArithmeticError("The unchanged schedule is not a feasible conservative incumbent.")
    while True:
        loops+=1
        A,lo,hi=mat.finalize(len(obj))
        remaining=max(.1,seconds-(perf_counter()-start))
        res=milp(np.asarray(obj),integrality=np.ones(len(obj)),bounds=Bounds(0.,1.),
                 constraints=LinearConstraint(A,lo,hi),
                 options={"time_limit":remaining,"mip_rel_gap":.001,"threads":1,"presolve":True,"random_seed":1130})
        if res.x is None:
            if res.status!=1:
                raise ArithmeticError(f"Integer master lacks a feasible solution: {res.message}")
            chosen=np.array(catalog.initial)
            status="retained known feasible incumbent after time limit"
        else:
            chosen=np.flatnonzero(res.x[:len(catalog.choices)]>.5)
            status=str(res.message)
        plan,load,seats,debt=catalog.decode(chosen)
        health=oracle.inspect(load,seats,debt)
        if with_cells and health.outside_cells:
            raise ArithmeticError("Integer solve left a certified electrical cell.")
        if not require_successor:
            # The diagnostic may observe failure afterwards; it installs no row
            # and has no influence on this normal-operation solve.
            break
        unsatisfied=set(health.violated)-installed.keys()
        if not unsatisfied:
            if health.violated:
                raise ArithmeticError("Exact capacity disjunction failed at a repeated slot.")
            break
        for t,p in sorted(unsatisfied):
            cols,levels=oracle.extend(mat,t,p,obj)
            installed[t,p]=cols
        if perf_counter()-start>=seconds:
            chosen=np.asarray(catalog.initial)
            plan,load,seats,debt=fallback
            health=initial_check
            status="feasible initial plan retained after separation budget"
            break
    cost=sum(catalog.choices[i].cost for i in chosen)
    dual=getattr(res,"mip_dual_bound",None)
    if dual is None:dual=np.nan
    gap=(cost-dual)/max(abs(cost),1.e-10)
    return MasterResult(plan,chosen,cost,float(dual),float(gap),perf_counter()-start,load,
                        health,loops,len(installed),(A.shape[0],A.shape[1],A.nnz),status)


def physical_replay(result,reference,cells):
    load=result.placed_load
    battery=reference["battery"]
    records=[]
    wind=[]
    for t,(p,b) in enumerate(zip(load,battery)):
        phase,i,loss=electrical_input(1000.*(p-b))
        model=BusModel(1000*p,1000*b)
        wind.append(i)
        records.append([t,abs(phase).max(),i.max(),model.alpha])
    tj,pchip,damage,sink,cycles=mission(wind)
    from electrical import CELLS,R_WIND
    watts=(4*pchip+R_WIND*np.asarray(wind)**2).sum(axis=1)*CELLS
    pg=(load-battery).sum(axis=1)+watts/1000.
    q=cells.q_kvar.to_numpy()
    node=int(reference["node"])
    voltage,current,pf=sweep(background(),pg,q,node)
    kva=np.hypot(pg,q)
    headroom=1250.*voltage[:,node-1]-kva
    return dict(min_voltage=float(voltage.min()),min_afe_headroom_kVA=headroom.min(),
                max_relative_damage=damage.max(),max_junction_C=tj.max(),
                peak_winding_A=np.max(wind),minimum_decay=np.min(np.array(records)[:,3]),
                procurement_USD=np.sum(np.load(OUT/"day_input.npz")["price"]*pg)*DT/1000.)


def study():
    ref=dict(np.load(OUT/"day_M4.npz"))
    nominal=np.load(OUT/"assign_M4.npz")["plan"]
    g=GangCatalog(nominal)
    cells=pd.read_csv(OUT/"robust_admission_cells.csv")
    orc=RecoveryOracle(cells,g)
    reports=[]
    for use,name in ((True,"certified"),(False,"point replay")):
        result=solve_master(g,orc,with_cells=use)
        check=physical_replay(result,ref,cells)
        namefile="certified" if use else "unrestricted"
        np.savez_compressed(OUT/f"admitted_jobs_{namefile}.npz",plan=result.plan,load=result.placed_load)
        reports.append(dict(model=name,jobs=len(result.plan),changed=np.sum(np.any(result.plan!=nominal,axis=1)),
                            members_outside_cells=result.health.outside_cells,
                            maximum_excursion_kW=result.health.maximum_excursion_kW,
                            minimum_recovery_margin=result.health.worst_service,
                            objective=result.cost,bound=result.lower_bound,gap=result.gap,
                            iterations=result.iterations,cut_count=result.cut_count,
                            rows=result.size[0],variables=result.size[1],nonzeros=result.size[2],
                            seconds=result.elapsed_s,status=result.status,**check))
        print(name,reports[-1],flush=True)
    pd.DataFrame(reports).to_csv(OUT/"certified_job_master.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        study()
