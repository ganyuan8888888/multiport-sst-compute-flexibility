"""Directional support on a union of validated boxes and independent pointwise ray replay."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from inputs import OUT
from electrical import VDC, FS, B, CELLS, device, exact_cycle, flow_phi, BusModel
from region_certificate import external_state, grid_upper, history
from thermal import RTH, TAU, RSINK, TSINK


@dataclass(frozen=True)
class CartesianUnion:
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def from_frame(cls, table):
        data=table[table.accepted]
        return cls(data[["low_a_W","low_b_W","low_q_var"]].to_numpy(),
                   data[["high_a_W","high_b_W","high_q_var"]].to_numpy())

    def point(self,x):
        p=np.asarray(x)
        return np.any(np.all((p[None,:]>=self.low)&(p[None,:]<=self.high),axis=1))

    def radial_intervals(self,center,direction,maximum):
        if len(self.low)==0:return []
        d=np.asarray(direction)
        origin=np.asarray(center)
        positive=d>1e-14
        negative=d< -1e-14
        flat=~(positive|negative)
        eligible=np.ones(len(self.low),bool)
        if flat.any():
            eligible=np.all((origin[flat]>=self.low[:,flat])&(origin[flat]<=self.high[:,flat]),axis=1)
        a=np.zeros(len(self.low));b=np.full(len(self.low),maximum,dtype=float)
        for k in np.flatnonzero(~flat):
            t0=(self.low[:,k]-origin[k])/d[k]
            t1=(self.high[:,k]-origin[k])/d[k]
            a=np.maximum(a,np.minimum(t0,t1))
            b=np.minimum(b,np.maximum(t0,t1))
        ix=np.flatnonzero(eligible&(b>=a))
        segments=[]
        for j in ix[np.argsort(a[ix],kind="mergesort")]:
            if segments and a[j]<=segments[-1][1]+1e-9:
                segments[-1]=(segments[-1][0],max(segments[-1][1],b[j]))
            else:
                segments.append((a[j],b[j]))
        return segments

    def linear_support(self, direction):
        if len(self.low)==0:
            return -np.inf,None
        v=np.asarray(direction)
        corners=np.where(v[None,:]>=0.,self.high,self.low)
        projection=corners@v
        k=np.argmax(projection)
        return projection[k],corners[k]

    def section(self,axis,x):
        indices=[j for j in range(3) if j!=axis]
        select=(self.low[:,axis]<=x)&(x<=self.high[:,axis])
        return self.low[select][:,indices],self.high[select][:,indices]


class PointReplay:
    def __init__(self,state,horizon=300.):
        self.state=state
        self.horizon=horizon

    def temperatures(self, amps, start):
        # Independent point replay uses fine time nodes at both thermal extremes
        # and temperature-dependent loss, not the maximum-pole comparison function.
        theta=start.theta.copy()
        plate=float(start.sink)
        initial=start.ambient+theta.sum(axis=1)+plate
        tx=initial.copy()
        highest=tx.copy()
        time=np.unique(np.r_[0.,np.geomspace(.001,min(.1,self.horizon),6),
                             np.geomspace(.1,self.horizon,16)]) if self.horizon>.1 else np.linspace(0.,self.horizon,12)
        for dt in np.diff(time):
            a=np.exp(-dt/TAU)
            b=np.exp(-dt/TSINK)
            for _ in range(18):
                p=device(amps,tx)
                next_theta=a*theta+(1.-a)*p[:,None]*RTH
                next_plate=b*plate+(1.-b)*RSINK*4.*p.sum()
                next_t=start.ambient+next_theta.sum(axis=1)+next_plate
                if np.max(abs(next_t-tx))<5e-8:break
                tx=next_t
            else:
                raise ArithmeticError("Nonlinear thermal check failed.")
            tx=next_t;theta=next_theta;plate=next_plate
            highest=np.maximum(highest,tx)
        return highest,tx

    def quantities(self,pa,pb):
        state=self.state
        p=np.array([pa,pb,state.p3])
        phi=flow_phi(p)
        _,amps=exact_cycle(phi/(2*np.pi),np.full(4,VDC))
        tmax,tlast=self.temperatures(amps,state.memory)
        model=BusModel(p+state.storage,state.storage)
        trip=np.r_[np.min(np.array(state.current_limit)-amps),
                   state.phase_limit-np.max(abs(phi)),
                   state.temperature_limit-tmax.max(),
                   state.terminal_kw_limit-np.max(abs(p))/1000.,
                   model.alpha-state.minimum_decay]
        # Separate envelope for the AC interface repeats the same design upper
        # allowance for front-end loss used to define this conditional slice.
        p_ac=grid_upper([p.sum(),p.sum()],amps,0.,state)
        qcap=np.sqrt(max(0.,(1.25e6*state.voltage_floor)**2-p_ac**2))
        return trip,qcap,amps,tlast

    def allowed(self,pa,pb,q):
        trip,qcap,_,_=self.quantities(pa,pb)
        return bool(self.state.recovered and np.all(trip>=0.) and abs(q)<=qcap)


def directional_study(prisms=False,prefix=""):
    cond=external_state("M4",168,False)
    oracle=PointReplay(cond)
    if prisms:
        low=["lo_a_W","lo_b_W","lo_Q_var"];high=["hi_a_W","hi_b_W","hi_Q_var"]
        table=pd.read_csv(OUT/"reactive_prism_cells.csv")
        cells=CartesianUnion(table[low].to_numpy(),table[high].to_numpy())
    else:
        table=pd.read_csv(OUT/"certified_region_cells.csv")
        cells=CartesianUnion.from_frame(table[(table.refinement==11)&(table.state==cond.label)])
    sec=cells.section(2,0.)
    # Find a point inside a certified box as the common reference for continuous travel.
    sizes=sec[1]-sec[0]
    if len(sizes)==0:raise ValueError("No validated Q=0 cross-section.")
    med=(sec[1]+sec[0])*.5
    start=med[np.argmin(np.sum(((med-np.array([210e3,210e3]))/4e5)**2,axis=1))]
    center=np.r_[start,0.]
    from threadpoolctl import threadpool_limits
    rows=[]
    # Use the physical sweep's explicit window, so a ray exiting the inspected
    # domain is identified instead of assigning that artificial end to the hardware.
    for idx,angle in enumerate(np.arange(72)*2.*np.pi/72):
        d=np.r_[np.cos(angle),np.sin(angle),0.]
        limits=CartesianUnion(np.array([[2e4,2e4,-4e5]]),np.array([[4.2e5,4.2e5,7e5]])).radial_intervals(center,d,1.e6)
        top=limits[0][1] if limits else 0.
        segments=cells.radial_intervals(center,d,top)
        contig=segments[0][1] if segments and segments[0][0]<1.e-8 else 0.
        samples=np.linspace(0.,top,7)
        accepted=[oracle.allowed(*(center+v*d)) for v in samples]
        if all(accepted):
            true=top
            censored=True
        else:
            first=accepted.index(False)
            if not first:
                raise ArithmeticError("Chosen certified origin fails the independent point replay.")
            lo,hi=samples[first-1],samples[first]
            for _ in range(15):
                mid=(lo+hi)*.5
                if oracle.allowed(*(center+d*mid)):lo=mid
                else:hi=mid
            true=lo;censored=False
        if contig>true+2.:
            raise ArithmeticError("Certified contiguous ray exceeds independent point replay.")
        rows.append(dict(angle_deg=np.rad2deg(angle),center_a_kW=center[0]/1000.,center_b_kW=center[1]/1000.,
                         certified_length_kW=contig/1000.,point_length_kW=true/1000.,
                         window_censored=censored,components=len(segments),
                         certified_a_kW=(center[0]+d[0]*contig)/1000.,
                         certified_b_kW=(center[1]+d[1]*contig)/1000.,
                         reference_a_kW=(center[0]+d[0]*true)/1000.,
                         reference_b_kW=(center[1]+d[1]*true)/1000.))
    pd.DataFrame(rows).to_csv(OUT/(prefix+"conditional_support_rays.csv"),index=False)


def thermal_memory_limits():
    from region_certificate import ThermalMemory
    day=dict(np.load(OUT/"day_M4.npz"))
    state=external_state("M4",168,False)
    prop=np.array([.34,.39,.27])
    rows=[]
    for name,slot,extra,inlet in (("Recorded 04 h",48,0.,38.),("Recorded 14 h",168,0.,38.),
                                 ("Warm plate",168,12.,46.),("Impaired cooling",168,19.,52.)):
        original=history(day,slot)
        memory=ThermalMemory(original.theta.copy(),original.sink+extra,inlet)
        for duration in np.geomspace(.1,300.,37):
            oracle=PointReplay(state,duration)
            def margin(pkw):
                phi=flow_phi(prop*pkw*1000.)
                _,amps=exact_cycle(phi/(2*np.pi),np.full(4,VDC))
                max_t,terminal=oracle.temperatures(amps,memory)
                return min((state.temperature_limit-max_t.max())/5.,
                           np.min(np.asarray(state.current_limit)-amps),
                           state.terminal_kw_limit-max(prop)*pkw)
            m0=margin(0.)
            grid=np.linspace(0.,1220.,19)
            ok=np.array([margin(v)>=0. for v in grid])
            if m0<0.:
                upper=0.;cause="initial temperature"
            elif ok.all():
                upper=grid[-1];cause="test ceiling"
            else:
                hi=np.flatnonzero(~ok)[0]
                upper=brentq(margin,grid[hi-1],grid[hi],xtol=.002)
                cause="physical constraint"
            peak=memory.ambient+memory.sink+memory.theta.sum(axis=1).max()
            rows.append(dict(history=name,duration_s=duration,admissible_kW=upper,
                             initial_Tj_C=peak,binding=cause))
    pd.DataFrame(rows).to_csv(OUT/"thermal_history_support.csv",index=False)


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        directional_study()
        thermal_memory_limits()
