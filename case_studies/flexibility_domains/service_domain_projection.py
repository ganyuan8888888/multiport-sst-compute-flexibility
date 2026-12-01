"""Certified continuous local cells and independent integer admission sections of the recovery game."""
from dataclasses import dataclass
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.spatial import ConvexHull
from scipy.optimize import brentq, minimize_scalar
from network import sweep, background, select_node
from recovery import kernel,snapshot
from recovery_geometry import ForwardOracle
from polyhedral_admission import CellPartition,SeparatingCuts,verify_without_separating_planes
from case_flex_slices import TerminalSection,GridCapability,SourceHeat
from case_recovery_sections import EventBins
from region_certificate import history
from dispatch import base
from rack_transfer import rack_loads,decide_fault
from task_recovery import PortRecovery
from checkpoints import normal
from inputs import OUT

METHODS=("M1","M2","M3","M4")
SLOTS=(48,96,144,168,216,252)
@dataclass(frozen=True)
class IntegerDemandSection:
    capacity: np.ndarray
    energy: np.ndarray
    debt: np.ndarray
    def brick_partition(self):
        lo=[];hi=[]
        for i,c in enumerate(self.capacity[:-1]):
            for j,e in enumerate(self.energy[:-1]):
                # Floor capacity/energy and round service debt up. No positive volume is
                # assigned above any explicitly computed integer maximum.
                h=self.debt[i,j]
                if h<=0:continue
                lo.append([c,1.5*e,0.])
                hi.append([self.capacity[i+1],1.5*self.energy[j+1],h])
        return CellPartition(np.array(lo),np.array(hi))

def recovery_metric(cases,transform):
    x=np.column_stack((cases.capacity,cases.energy_units*1.5,cases.required_debt))
    coords=transform.coordinates(x)
    differences=np.diff(coords,axis=0)[cases.slot.to_numpy()[1:]>cases.slot.to_numpy()[:-1]]
    second=np.cov(differences.T)
    floor=(np.array([1.,1.5,1.])/transform.extent)**2
    scale=np.sqrt(np.maximum(np.diag(second),floor))
    standard=second/scale[:,None]/scale[None,:]
    return np.linalg.inv(.5*standard+.5*np.eye(3))

def continuous_recovery_cells(prefix="",frontier="backward_forward_frontier.csv"):
    f=pd.read_csv(OUT/frontier)
    missions=pd.read_csv(OUT/(prefix+"daily_recovery_samples.csv")).query("heat_shift_K==0 and method=='M4'").sort_values(["port","slot"])
    stored={};rows=[]
    # Cold and hot conditioned sets are certified independently.
    for heat in (1,3):
        part=f[(f.horizon==6)&(f.heat==heat)&(f.pipeline==0)]
        grid=part.pivot(index="capacity",columns="energy_units",values="inverse_max_debt")
        explicit=part.pivot(index="capacity",columns="energy_units",values="forward_max_debt")
        if not np.array_equal(np.maximum(grid,-1),np.maximum(explicit,-1)):
            raise ArithmeticError("Forward and backward integer frontiers disagree")
        field=IntegerDemandSection(grid.index.to_numpy(),grid.columns.to_numpy(),grid.to_numpy())
        cells=field.brick_partition();cuts=SeparatingCuts(cells,recovery_metric(missions,cells.transform))
        inner=cuts.support_set()
        hull,checks=verify_without_separating_planes(inner,cells)
        v=cells.transform.physical(inner);physical=ConvexHull(v)
        # Verify every integer point inside the polyhedron against a separate explicit forward oracle.
        checked=0;failures=0
        for cap in field.capacity:
            oracle=ForwardOracle(int(cap))
            for e in field.energy:
                candidates=np.arange(max(0,int(grid.values.max()))+1)
                points=np.column_stack((np.full(len(candidates),cap),np.full(len(candidates),1.5*e),candidates))
                contains=np.max(points@physical.equations[:,:3].T+physical.equations[:,3],axis=1)<1e-7
                selected=candidates[contains]
                if len(selected):
                    boundary=oracle.boundary(int(e),heat,0,6)
                    checked+=len(selected);failures+=int(np.sum(selected>boundary))
        if failures:raise ArithmeticError("Local polyhedron contains an unreachable integer service state")
        suffix=str(heat)
        stored["v"+suffix]=v;stored["f"+suffix]=physical.simplices;stored["union_volume"+suffix]=cells.physical_volume
        rows.append((heat,len(v),len(physical.simplices),physical.volume,cells.physical_volume,physical.volume/cells.physical_volume,
                     checked,failures,len(checks),checks[:,-1].max()))
    np.savez_compressed(OUT/(prefix+"certified_recovery_polytopes.npz"),**stored)
    pd.DataFrame(rows,columns=["heat","vertices","faces","inner_volume","union_volume","fraction","integer_points","false_positive",
                              "external_boxes","max_radius"]).to_csv(OUT/(prefix+"certified_recovery_polytopes.csv"),index=False)

@dataclass(frozen=True)
class FaultGuard:
    remaining_capacity: int
    usable_quanta: int
    heat_class: int
    ingress_debt: int
    def classify(self,horizon):
        raw=int(kernel(self.remaining_capacity,horizon)[0,self.usable_quanta,self.heat_class,0])
        return raw>=self.ingress_debt
    def independent(self,horizon,oracles):
        model=oracles[self.remaining_capacity]
        return model.feasible(self.usable_quanta,self.heat_class,0,self.ingress_debt,horizon)

class RecoveryAdmission:
    def __init__(self,slot,policy="M4",pre_event=False):
        self.slot=slot
        self.day=dict(np.load(OUT/f"day_{policy}.npz"))
        self.inference=np.load(OUT/"day_input.npz")["inference"][slot]
        self.memory=history(self.day,slot)
        self.original=self.day["seats"][slot].astype(int)
        self.load=self.day["load"][slot].copy()
        self.command=self.day["battery"][slot].copy()
        self.pending=self.day["pending"][slot]
        self.energy=(self.day["energy"][slot-1] if slot else np.full(3,100.)).copy() if pre_event else self.day["energy"][slot].copy()
        self.active=base()[3]
        self.grid=GridCapability(pcc_pu=.95)
        self.background=background()[self.slot]
        self.node,_=select_node()
        source_T=self.memory.ambient+self.memory.sink+self.memory.theta.sum(axis=1)[0]
        self.front=SourceHeat.from_temperature(float(source_T))
        self.oracles={n:ForwardOracle(n) for n in range(11)}
    def electrical(self,seats):
        gross=self.load+(seats-self.original)*self.active
        site=TerminalSection.make(gross-self.command,self.command,self.memory)
        qmax,at_rating,_=self.grid.apparent_current(site,self.front,self.grid.maximum)
        voltage_factor=np.sqrt(3.)*self.grid.voltage/1000.
        qref=float(self.day["q"][self.slot])
        def power_at(current):
            return self.grid.apparent_current(site,self.front,current)[1]
        def solve_q(q):
            def residual(current):
                return voltage_factor*current-np.hypot(power_at(current),q)
            # A reactive command within the conservative converter circle has
            # a continuous lower-current crossing in the operating quadrant.
            if residual(self.grid.maximum)<-1.e-8:
                return (np.inf,at_rating,q,np.nan,np.nan,np.nan,np.nan,np.nan)
            current=brentq(residual,0.,self.grid.maximum+1.e-8,xtol=1.e-9)
            pg=power_at(current)
            peak,_,_=self.front.endpoint(current,site,self.grid.duration)
            v,i,_=sweep(self.background,np.array([pg]),q,node=self.node)
            vmin,vmax,imax=v.min(),v.max(),i.max()
            violation=max(0.,.95-vmin,vmax-1.05,imax/300.-1.,peak/88.-1.)
            return (violation,pg,q,vmin,vmax,imax,current,peak)
        dispatch=float(np.clip(qref,-qmax,qmax))
        best=solve_q(dispatch)
        if site.thermal_ok() and best[0]>1.e-9 and qmax>0.:
            # Allow recourse in Q at the same seat placement and stored energy.
            # Search the grid for all components, then refine their feasible edges.
            trial=np.unique(np.r_[-qmax,dispatch,np.linspace(-qmax,qmax,21),qmax])
            points=[solve_q(float(x)) for x in trial]
            candidates=[best,*points]
            for left,right in zip(points[:-1],points[1:]):
                if (left[0]<=1.e-9)!=(right[0]<=1.e-9):
                    a,b=left[2],right[2]
                    good=left[0]<=1.e-9
                    for _ in range(23):
                        mid=(a+b)/2.
                        if (solve_q(mid)[0]<=1.e-9)==good:a=mid
                        else:b=mid
                    candidates.append(solve_q(a if good else b))
            if all(p[0]>1.e-9 for p in candidates):
                for j in range(1,len(trial)-1):
                    if points[j][0]<=min(points[j-1][0],points[j+1][0]):
                        sol=minimize_scalar(lambda x:solve_q(x)[0],bounds=(trial[j-1],trial[j+1]),
                                            method="bounded",options={"xatol":1.e-7})
                        candidates.append(solve_q(sol.x))
            best=min(candidates,key=lambda p:(0. if p[0]<=1.e-9 else p[0],abs(p[2]-qref)))
        feasible=bool(site.thermal_ok() and best[0]<=1.e-9)
        _,pg,q,vmin,vmax,imax,current,peak=best
        return site,pg,qmax,feasible,(q,vmin,vmax,imax,current,peak)
    def enumerate_sections(self):
        rows=[];q_cmd=self.day["q"][self.slot]
        for a,b in product(range(int(self.inference[0]),25),range(int(self.inference[1]),25)):
            seats=self.original.copy();seats[:2]=[a,b]
            site,pg,qmax,electrical,network=self.electrical(seats)
            guards=[FaultGuard(*snapshot(p,seats,self.energy,site.junction[1:],self.pending[p],self.inference)) for p in range(3)]
            for horizon in (1,3,6):
                inverse=np.array([g.classify(horizon) for g in guards])
                # Verify the full A/B section against an independent chronological AND/OR search.
                forward=np.array([g.independent(horizon,self.oracles) for g in guards])
                if not np.array_equal(inverse,forward):
                    raise ArithmeticError("Projected admission disagrees with forward replay")
                rows.append((self.slot,horizon,a,b,pg,qmax,q_cmd,site.rms.max(),max(site.junction),site.decay,
                             electrical,*inverse,bool(electrical and inverse.all()),*network))
        return rows
def admission_sections(policy="M4",prefix=""):
    rows=[]
    for slot in (48,168,252):
        # Release cached forward states between initial histories.
        scope=RecoveryAdmission(slot,policy,pre_event=bool(prefix));rows.extend(scope.enumerate_sections())
        ForwardOracle.feasible.cache_clear()
    pd.DataFrame(rows,columns=["slot","horizon","seats_A","seats_B","grid_kW","Qmax","Q_dispatch",
                              "peak_A","peak_C","decay_s","electrical","after_A","after_B","after_C",
                              "recoverable","Q_recourse","Vmin_pu","Vmax_pu","feeder_peak_A","front_current_A",
                              "front_peak_C"]).to_csv(OUT/(prefix+"all_outage_seat_sections.csv"),index=False)

def attributed_work(method,policy=None,masks=None):
    plant=rack_loads(method);cohort=normal(method,save=False);rows=[]
    for slot,failed in product(SLOTS,range(3)):
        options={} if masks is None else {"override":masks[slot]}
        arm,route,held,_,_=decide_fault(policy or method,slot,failed,plant,**options)
        meter=EventBins(slot)
        episode=PortRecovery(method,failed,slot,6,cohort,wiring=(route,held,plant[0]),recorder=meter)
        result,_=episode.run();clock=meter.finish()
        if np.any(np.abs(meter.compute[:,failed])>1e-7):
            raise ArithmeticError("Work attributed to an isolated physical port")
        for t,sec in enumerate(clock):
            rows.append((method,slot,failed+1,sec,*meter.compute[t],*meter.recovery[t],result["all_restored"]))
    return rows

def event_attribution():
    rows=[]
    with ProcessPoolExecutor(4) as pool:
        for group in pool.map(attributed_work,METHODS):rows.extend(group)
    cols=["method","slot","failed","sec"]+["rate_"+p for p in "ABC"]+["recovery_"+p for p in "ABC"]+["restored"]
    pd.DataFrame(rows,columns=cols).to_csv(OUT/"postfault_work_attribution.csv",index=False)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        for key in sys.argv[1:] or ("geometry","admission","work"):
            {"geometry":continuous_recovery_cells,"admission":admission_sections,"work":event_attribution}[key]()
