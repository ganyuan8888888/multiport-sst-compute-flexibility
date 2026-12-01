"""Sections of the nonlinear capability region at fixed task, storage and thermal states."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from electrical import VDC,FS,CELLS,R_WIND,device,exact_cycle,flow_phi
from frontend import FeederInterface
from operating_derivatives import magnetic_tangent,advance_temperature
from region_certificate import history
from sampled_ports import state_matrices
from recovery import kernel
from thermal import TAU,RTH,TSINK,RSINK,relative_range
from inputs import OUT


@dataclass
class SourceHeat:
    theta: np.ndarray
    plate: float
    ambient: float
    initial: float

    @classmethod
    def from_temperature(cls,initial,ambient=38.):
        if initial<ambient:
            raise ValueError("Initial junction must be above coolant.")
        package_fraction=.58
        total=initial-ambient
        return cls(total*package_fraction*RTH/RTH.sum(),total*(1-package_fraction),ambient,initial)

    def endpoint(self,i,j,seconds=300.):
        a=np.exp(-seconds/TAU)
        b=np.exp(-seconds/TSINK)
        stored=self.ambient+self.theta@a+self.plate*b
        # Four active SiC positions on the same heat sink in one grid bridge.
        single=np.sum((1.-a)*RTH)+4.*RSINK*(1.-b)
        t=stored
        for _ in range(20):
            loss=float(device(np.array([i]),t,FeederInterface().carrier_hz)[0])
            v=stored+single*loss
            if abs(v-t)<1e-10:break
            t=v
        return float(max(t,self.initial)),float(t),float(loss)

@dataclass
class TerminalSection:
    supply_kW: float
    distribution: np.ndarray
    net_kW: np.ndarray
    rms: np.ndarray
    junction: np.ndarray
    removed_W: float
    decay: float
    phase: np.ndarray
    start: np.ndarray

    @classmethod
    def make(cls,net_kW,battery,memory,hold=300.):
        field=magnetic_tangent(net_kW*1000.)
        heat=advance_temperature(field,memory.theta,memory.sink,memory.ambient,hold)
        wind_loss=CELLS*(4*heat.switch_watts+R_WIND*field.rms**2).sum()
        a,b=state_matrices((net_kW+battery)*1000.,battery*1000.,field.phase[1:],np.full(3,VDC))
        return cls(net_kW.sum()+wind_loss/1000.,net_kW/max(abs(net_kW.sum()),1e-12),
                   net_kW,field.rms,heat.junction,wind_loss,-np.linalg.eigvals(a).real.max(),
                   field.phase,memory.ambient+memory.theta.sum(axis=1)+memory.sink)

    def static_ok(self):
        return bool(np.all(abs(self.net_kW)<=450.) and max(abs(self.phase))<=.85 and
                    np.all(self.rms<=np.array([38.,28.,28.,28.])))

    def dynamic_ok(self):
        return self.static_ok() and self.decay>=6.

    def thermal_ok(self):
        return self.dynamic_ok() and max(max(self.junction),max(self.start))<=88.

class GridCapability:
    def __init__(self,pcc_pu=.95,derating=1.,duration=300.):
        self.cfg=FeederInterface()
        self.voltage=self.cfg.line_voltage*pcc_pu
        self.maximum=self.cfg.rated_current*derating
        self.duration=duration

    def apparent_current(self,site,source,i):
        if i<0:raise ValueError("RMS current is unsigned.")
        _,_,loss=source.endpoint(i,site,self.duration)
        front_loss=self.cfg.cells*4.*loss+3*self.cfg.series_resistance*i**2
        grid_kW=site.supply_kW+front_loss/1000.
        apparent=np.sqrt(3.)*self.voltage*i/1000.
        return np.sqrt(max(0.,apparent**2-grid_kW**2)),grid_kW,front_loss

    def limit_for_history(self,site,initial,damage_budget=None):
        h=SourceHeat.from_temperature(initial)
        def residual(i):
            peak,end,loss=h.endpoint(i,site,self.duration)
            thermal=88.-peak
            if damage_budget is None:
                return thermal
            # Increment attributable to this declared single open half-cycle.
            # The comparison is an excursion starting from the specified initial state.
            damage=.5*relative_range(abs(end-initial),.5*(end+initial))
            return min(thermal,(damage_budget-damage)*20/max(damage_budget,1.e-12))
        # Cooling can consume the same half-cycle budget as heating, so a scan
        # first locates all feasible components before refining boundaries.
        full=np.linspace(0.,self.maximum,49)
        val=np.array([residual(i) for i in full])
        candidates=list(full[val>=0])
        for a,b,fa,fb in zip(full[:-1],full[1:],val[:-1],val[1:]):
            if fa*fb<0:
                candidates.append(brentq(residual,a,b,xtol=1.e-10))
        if not candidates:return np.nan,np.nan
        q,grid,front=self.apparent_current(site,h,max(candidates))
        attainable=np.sqrt(3.)*self.voltage*max(candidates)/1000.-abs(grid)
        if attainable<-1e-8:return np.nan,np.nan
        return q,max(candidates)

def generator():
    d=dict(np.load(OUT/"day_M4.npz"))
    memory=history(d,168)
    battery=d["battery"][168]
    names=["balanced","A concentrated","B concentrated"]
    fractions=np.array([[.34,.35,.31],[.62,.22,.16],[.15,.67,.18]])
    x=np.linspace(95.,1030.,103)
    hold=300.
    gr=GridCapability(duration=hold)
    source_base=SourceHeat.from_temperature(54.)
    rows=[]
    thermal_rows=[]
    life_rows=[]
    for label,shares in zip(names,fractions):
        for target in x:
            s=TerminalSection.make(target*shares,battery,memory,hold)
            q_rated=np.sqrt(max(0.,(1250.*.95)**2-target**2))
            q_elect,i_grid,_=gr.apparent_current(s,source_base,gr.maximum)
            q_stat=q_elect if s.static_ok() else np.nan
            q_dyn=q_elect if s.dynamic_ok() else np.nan
            qmax,i=gr.limit_for_history(s,54.)
            qthermal=qmax if s.thermal_ok() else np.nan
            rows.append((label,target,i_grid,q_rated,q_stat,q_dyn,qthermal,s.decay,s.rms.max(),max(s.junction)))
            if label=="balanced":
                for initial in (44.,60.,76.,86.):
                    # A firm 15 s response includes the heat held at command arrival.
                    short=GridCapability(duration=15.)
                    qh,ih=short.limit_for_history(s,initial)
                    thermal_rows.append((target,initial,qh if s.thermal_ok() else np.nan,ih))
                for initial in (38.,54.):
                    for budget in np.logspace(-6,0,7):
                        qb,ib=gr.limit_for_history(s,initial,budget)
                        life_rows.append((target,initial,budget,qb if s.thermal_ok() else np.nan,ib))
    pd.DataFrame(rows,columns=["allocation","net_kW","grid_kW_at_rating","nameplate_kvar",
                   "static_kvar","dynamic_kvar","thermal_kvar","decay_s","highest_A","highest_C"]).to_csv(OUT/"boundary_layers.csv",index=False)
    pd.DataFrame(thermal_rows,columns=["net_kW","initial_C","Q_max_kvar","I_max_A"]).to_csv(OUT/"boundary_initial_heat.csv",index=False)
    pd.DataFrame(life_rows,columns=["net_kW","initial_C","remaining_halfcycle_budget","Q_max_kvar","I_max_A"]).to_csv(OUT/"boundary_life_budget.csv",index=False)


def boundary_derivative():
    # Binding junction-temperature condition in a 15 s overload test on a fixed
    # converter. Here current is a capability coordinate, not a scheduled overcurrent.
    cfg=FeederInterface()
    duration=15.
    a=np.exp(-duration/TAU)
    b=np.exp(-duration/TSINK)
    hot_limit=88.
    stored_fraction=.58
    sensitivity=stored_fraction*(RTH@a)/RTH.sum()+(1-stored_fraction)*b
    K=((1.-a)*RTH).sum()+4*RSINK*(1.-b)
    rows=[]
    for init in np.linspace(45.,84.,49):
        def limit(temperature):
            model=SourceHeat.from_temperature(temperature)
            initial=38.+model.theta@a+model.plate*b
            def heat(i):
                return initial+K*device(np.atleast_1d(i),hot_limit,cfg.carrier_hz)[0]-hot_limit
            return brentq(heat,0.,400.,xtol=7e-11)
        I=limit(init)
        r=np.interp(hot_limit,[25.,75.,125.,175.],[.008,.0098,.0124,.0157])
        nodes=np.array([0.,25.,75.,150.,225.,300.])
        energy=np.array([.52,1.02,2.02,3.37,5.06,6.95])*1e-3
        j=int(np.searchsorted(nodes,I*np.sqrt(2.),side="right"))-1
        de=(energy[j+1]-energy[j])/(nodes[j+1]-nodes[j]) if 0<=j<len(nodes)-1 else 0.
        derivative_loss=I*r+cfg.carrier_hz*VDC/600.*(1+.0011*(hot_limit-25.))*de*np.sqrt(2.)
        theor=-sensitivity/(K*derivative_loss)
        finite=(limit(init+.01)-limit(init-.01))/.02
        rows.append((init,I,theor,finite,abs(finite-theor)))
    p=pd.DataFrame(rows,columns=["initial_C","thermal_I_boundary_A","analytic_A_per_K","reoptimized_A_per_K","error_A_per_K"])
    if p.error_A_per_K.max()>2.e-5:raise ArithmeticError("Thermal directional derivative disagrees with repeated root solves.")
    p.to_csv(OUT/"history_boundary_derivative.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        generator()
        boundary_derivative()
