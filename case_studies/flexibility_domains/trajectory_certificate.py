"""Causal propagation of an independent interval for each five-minute command.

The nominal integer placement is fixed. Load, battery power and reactive commands
have independent, bounded perturbations on each interval. A common quadratic
form is used for the entire sequence of frozen fast linearizations when possible.
These sufficient certificates are for the stated sampled, constant-workpoint
slow model. Fast modulation of a command inside a slot is a different experiment.
"""
from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np
from scipy.linalg import eigvalsh, expm, matrix_balance, solve_continuous_lyapunov
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
import pandas as pd

from electrical import B, FS, VDC, BusModel, device, exact_cycle, flow_phi
from inputs import OUT
from recovery import kernel, snapshot
from region_certificate import (ThermalMemory, a_variation, grid_upper,
                                history, lower_decay, prove_branch, up)
from sampled_ports import state_matrices
from thermal import RTH, TAU, RSINK, TSINK


def down(x):
    value=np.asarray(x,dtype=float)
    return np.nextafter(value-80.*np.finfo(float).eps*np.maximum(abs(value),1.),-np.inf)


@dataclass(frozen=True)
class Interval:
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        a=np.asarray(self.lo,dtype=float)
        b=np.asarray(self.hi,dtype=float)
        if a.shape!=b.shape or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)) or np.any(a>b):
            raise ValueError("An interval needs finite, ordered arrays in common coordinates.")
        object.__setattr__(self,"lo",a)
        object.__setattr__(self,"hi",b)

    @classmethod
    def constant(cls,x):
        value=np.asarray(x,dtype=float)
        return cls(value,value.copy())

    @classmethod
    def around(cls,x,radius):
        r=np.asarray(radius,dtype=float)
        if np.any(r<0):
            raise ValueError("Uncertainty radii must be nonnegative.")
        return cls(down(x-r),up(x+r))

    def plus(self,other):
        return Interval(down(self.lo+other.lo),up(self.hi+other.hi))

    def minus(self,other):
        return Interval(down(self.lo-other.hi),up(self.hi-other.lo))

    def midpoint(self):
        return (self.lo+self.hi)*.5

    def radius(self):
        return (self.hi-self.lo)*.5

    def worst_abs(self):
        return np.maximum(np.abs(self.lo),np.abs(self.hi))

    def corners(self):
        for bits in product((False,True),repeat=self.lo.size):
            yield np.where(np.asarray(bits).reshape(self.lo.shape),self.hi,self.lo)

    def contains(self,value,atol=1e-8):
        return bool(np.all(self.lo-atol<=value) and np.all(value<=self.hi+atol))


@dataclass(frozen=True)
class ElectrothermalMemory:
    poles: Interval
    plate: Interval
    ambient: float

    @classmethod
    def inherit(cls,normal,ambient=38.):
        return cls(Interval.constant(normal.theta),Interval.constant(normal.sink),float(ambient))

    def junction(self):
        return Interval(down(self.ambient+self.poles.lo.sum(axis=1)+self.plate.lo),
                        up(self.ambient+self.poles.hi.sum(axis=1)+self.plate.hi))

    def advance(self,amps,dt,limit):
        if dt<=0:
            raise ValueError("Thermal time increments are positive.")
        ea=np.exp(-dt/TAU)
        es=np.exp(-dt/TSINK)
        j0=self.junction()
        # The hard-switching design loss is monotone in RMS current and junction
        # temperature on the tabulated branch. Start with the common hardware
        # ceiling and tighten the a priori maximum using comparison twice.
        upper=np.maximum(j0.hi,limit)
        lower_t=np.full(4,self.ambient)
        final=None
        peak=None
        for _ in range(5):
            high_loss=device(amps.hi,upper)
            low_loss=device(amps.lo,lower_t)
            poles=Interval(down(ea*self.poles.lo+low_loss[:,None]*RTH*(1.-ea)),
                           up(ea*self.poles.hi+high_loss[:,None]*RTH*(1.-ea)))
            plate=Interval(down(es*self.plate.lo+4.*RSINK*low_loss.sum()*(1.-es)),
                           up(es*self.plate.hi+4.*RSINK*high_loss.sum()*(1.-es)))
            peak=up(self.ambient+np.maximum(self.poles.hi,poles.hi).sum(axis=1)+max(self.plate.hi,plate.hi))
            final=ElectrothermalMemory(poles,plate,self.ambient)
            # A candidate upper solution above the design threshold cannot prove
            # feasibility. Its states are usable for a diagnostic trajectory only.
            if np.any(peak>upper+1e-8):
                break
            if np.max(upper-peak)<1e-6:
                break
            upper=peak
        return final,peak


@dataclass(frozen=True)
class StoredEnergy:
    value: Interval
    eta_ch: float=np.sqrt(.85)
    eta_dis: float=np.sqrt(.85)

    def rate(self,power):
        p=np.asarray(power)
        return -np.where(p>=0,p/self.eta_dis,p*self.eta_ch)/1000.

    def advance(self,battery,seconds):
        h=seconds/3600.
        change=Interval(down(h*self.rate(battery.hi)),up(h*self.rate(battery.lo)))
        return StoredEnergy(self.value.plus(change),self.eta_ch,self.eta_dis)


@dataclass(frozen=True)
class FastEnvelope:
    winding: Interval
    phase: Interval
    state_matrix: np.ndarray
    matrix_radius: np.ndarray
    alpha: float
    branch_contraction: float


def enclose_link(load,battery):
    power=load.minus(battery)
    proof=prove_branch(power.midpoint(),power.radius())
    if proof is None:
        return None
    phase=np.r_[0.,proof.phi]
    currents=exact_cycle(phase/(2*np.pi),np.full(4,VDC))[1]
    change=up(abs(B)@(VDC*np.r_[0.,proof.radius]/(2*np.pi*FS)))
    winding=Interval(np.maximum(0.,down(currents-change)),up(currents+change))
    a,b=state_matrices(load.midpoint(),battery.midpoint(),proof.phi,np.full(3,VDC))
    variation=a_variation(proof,load.radius())
    from electrical import TAUS
    variation[9:12,:3]=np.diag(up(battery.radius()/(VDC**2*TAUS)))
    alpha,_=lower_decay(a,variation,6.)
    return FastEnvelope(winding,Interval.around(proof.phi,proof.radius),a,variation,
                        float(alpha),float(proof.contraction))


@dataclass(frozen=True)
class SharedLyapunov:
    weight: np.ndarray
    scale: np.ndarray
    rate: float

    @classmethod
    def fit(cls,linearizations,rate=6.):
        if not linearizations:
            raise ValueError("At least one drift matrix is required.")
        matrices=[x.state_matrix for x in linearizations]
        nominal=np.mean(matrices,axis=0)
        ab,transform=matrix_balance(nominal,permute=False)
        scale=np.diag(transform)
        shifted=ab+rate*np.eye(len(ab))
        if np.max(np.linalg.eigvals(shifted).real)>=0.:
            return None
        weight=solve_continuous_lyapunov(shifted.T,-np.eye(len(ab)))
        weight=(weight+weight.T)/2.
        if np.linalg.eigvalsh(weight)[0]<=0.:
            return None
        return cls(weight,scale,rate)

    def bound(self,linearization):
        balanced=linearization.state_matrix*(self.scale[None,:]/self.scale[:,None])
        radius=linearization.matrix_radius*(self.scale[None,:]/self.scale[:,None])
        W=self.weight
        center=balanced.T@W+W@balanced
        enclosure=np.abs(W)@radius
        symmetric=up(enclosure+enclosure.T)
        inflation=np.linalg.norm(symmetric,2)+32*np.finfo(float).eps*np.linalg.norm(center,2)
        lhs=center+np.eye(len(center))*inflation
        return float(down(-.5*np.max(eigvalsh(lhs,W))))

    def metric_condition(self):
        inv=1./self.scale
        native=self.weight*(inv[:,None]*inv[None,:])
        z=eigvalsh(native)
        return float(z[-1]/z[0])


@dataclass(frozen=True)
class DesignLimits:
    winding_A: tuple=(38.,28.,28.,28.)
    phase_rad: float=.85
    junction_C: float=88.
    temperature_limit: float=88.
    minimum_decay: float=6.
    ac_VA: float=1.25e6
    voltage_floor: float=.95
    branch_W: float=450000.
    energy_floor: float=43.
    energy_ceiling: float=178.


def recovery_margins(day,arrivals,slot,energy,temperature):
    residual=[]
    for port in range(3):
        cap,e,h,debt=snapshot(port,day["seats"][slot],energy.lo,temperature.hi[1:],
                              day["pending"][slot,port],arrivals[slot])
        residual.append(int(kernel(cap)[0,e,h,0]-debt))
    return np.asarray(residual)


@dataclass
class TubeStep:
    slot: int
    load: Interval
    battery: Interval
    q: Interval
    start: ElectrothermalMemory
    finish: Optional[ElectrothermalMemory]
    energy: StoredEnergy
    fast: Optional[FastEnvelope]
    margins: dict


class SequenceCertificate:
    def __init__(self,day,arrivals,limits=None):
        self.day=day
        self.arrivals=arrivals
        self.limits=limits or DesignLimits()

    def initialize(self,slot):
        history0=history(self.day,slot)
        e0=np.full(3,100.) if slot==0 else self.day["energy"][slot-1]
        return ElectrothermalMemory.inherit(history0),StoredEnergy(Interval.constant(e0))

    def next(self,slot,load,battery,q,memory,stored,dt=300.):
        design=self.limits
        power=load.minus(battery)
        energy=stored.advance(battery,dt)
        fast=enclose_link(load,battery)
        margins={"terminal_W":design.branch_W-power.worst_abs().max(),
                 "battery_W":100000.-battery.worst_abs().max(),
                 "energy_floor_kWh":(energy.value.lo-design.energy_floor).min(),
                 "energy_ceiling_kWh":(design.energy_ceiling-energy.value.hi).min()}
        if fast is None:
            margins["phase_branch"]=-np.inf
            return TubeStep(slot,load,battery,q,memory,None,energy,None,margins)
        end,peak=memory.advance(fast.winding,dt,design.junction_C)
        interval_total=(power.lo.sum(),power.hi.sum())
        upper_s=grid_upper(interval_total,fast.winding.hi,float(q.worst_abs()),design)
        # Worst pre- and post-command energy and temperature bound all possible
        # recoveries at these two sample boundaries. The fixed integer occupancy
        # and recorded rollback belong to this slot.
        start_recovery=recovery_margins(self.day,self.arrivals,slot,stored.value,memory.junction())
        end_recovery=recovery_margins(self.day,self.arrivals,slot,energy.value,end.junction())
        margins.update(winding_A=np.min(np.asarray(design.winding_A)-fast.winding.hi),
                       phase_rad=design.phase_rad-fast.phase.worst_abs().max(),
                       thermal_K=design.junction_C-peak.max(),
                       apparent_VA=design.ac_VA*design.voltage_floor-upper_s,
                       sampled_decay=fast.alpha-design.minimum_decay,
                       recovery_jobs=float(min(start_recovery.min(),end_recovery.min())))
        return TubeStep(slot,load,battery,q,memory,end,energy,fast,margins)

    def propagate(self,first,commands):
        memory,energy=self.initialize(first)
        output=[]
        for j,cmd in enumerate(commands):
            step=self.next(first+j,*cmd,memory,energy)
            output.append(step)
            if step.finish is None:
                break
            memory=step.finish
            energy=step.energy
        complete=len(output)==len(commands) and all(x.fast is not None for x in output)
        if complete:
            common=SharedLyapunov.fit([x.fast for x in output])
            for st in output:
                st.margins["common_decay"]=(common.bound(st.fast)-self.limits.minimum_decay
                                            if common is not None else -np.inf)
        return output


def daily_commands(day,start,count,radius,rho_battery,voltage_derate=.90):
    commands=[]
    for t in range(start,start+count):
        center=day["load"][t]*1000.
        storage=day["battery"][t]*1000.
        # Adjustable bounds stay inside the physical branch. Dispatch uncertainty
        # can only move inward at an active nameplate, even at a boundary solution.
        db=rho_battery*1000.
        bat=Interval(np.maximum(-1.e5,storage-db),np.minimum(1.e5,storage+db))
        q=day["q"][t]*voltage_derate*1000.
        commands.append((Interval.around(center,np.full(3,radius*1000.)),bat,Interval.around(q,2500.)))
    return commands


def physical_reference(day,st,stored,mem,commands):
    from support_certification import PointReplay
    load,battery,q=commands
    volts=np.full(4,VDC)
    power=load-battery
    lag=flow_phi(power)
    rms=exact_cycle(lag/(2*np.pi),volts)[1]
    # Thermal states are independently integrated as an ODE; the slow endpoint
    # is retained and becomes the next slot's initial thermal state.
    from scipy.integrate import solve_ivp
    initial=np.r_[mem.theta.ravel(),mem.sink]
    def derivatives(t,state):
        theta=state[:-1].reshape(4,-1)
        plate=state[-1]
        j=mem.ambient+plate+theta.sum(axis=1)
        chip=device(rms,j)
        return np.r_[((chip[:,None]*RTH-theta)/TAU).ravel(),(4*RSINK*chip.sum()-plate)/TSINK]
    result=solve_ivp(derivatives,(0.,300.),initial,method="BDF",rtol=2.e-7,atol=4.e-8)
    if not result.success:raise ArithmeticError(result.message)
    final=result.y[:,-1]
    material=ThermalMemory(final[:-1].reshape(4,-1),final[-1],mem.ambient)
    energy=stored+300./3600.*np.where(battery>=0,-battery/np.sqrt(.85),-battery*np.sqrt(.85))/1000.
    stability=BusModel(load,battery).alpha
    return material,energy,rms,stability


def study():
    day=dict(np.load(OUT/"day_M4.npz"))
    arrivals=np.load(OUT/"day_input.npz")["inference"]
    model=SequenceCertificate(day,arrivals)
    records=[]; thermal=[]
    for start in (48,96,144,168,216,252):
        for width,db in ((0.,0.),(.5,.1),(1.5,.4),(5.,1.)):
            commands=daily_commands(day,start,6,width,db)
            steps=model.propagate(start,commands)
            for step in steps:
                rec=dict(start=start,slot=step.slot,load_halfwidth_kW=width,battery_halfwidth_kW=db)
                rec.update(step.margins)
                rec["accepted"]=all(v>=-1.e-9 for v in step.margins.values())
                records.append(rec)
    frame=pd.DataFrame(records)
    frame.to_csv(OUT/"multiperiod_certificates.csv",index=False)
    # Common held-out inputs, generated independently of any pass/fail result.
    audit=[]
    for start in (48,168):
        width=1.5
        commands=daily_commands(day,start,6,width,.4)
        steps=model.propagate(start,commands)
        z=qmc.Sobol(7*len(commands),scramble=True,seed=816+start).random_base2(3)
        for n,point in enumerate(z.reshape(-1,len(commands),7)):
            mem=history(day,start)
            energy=day["energy"][start-1].copy()
            for j,(slot,unc) in enumerate(zip(steps,point)):
                a,b,q=commands[j]
                values=(a.lo+unc[:3]*(a.hi-a.lo),b.lo+unc[3:6]*(b.hi-b.lo),q.lo+unc[6]*(q.hi-q.lo))
                mem,energy,rms,alpha=physical_reference(day,slot,energy,mem,values)
                if slot.fast is None:break
                dT=max(np.max(mem.theta-slot.finish.poles.hi),np.max(slot.finish.poles.lo-mem.theta),
                       float(mem.sink-slot.finish.plate.hi),float(slot.finish.plate.lo-mem.sink))
                ok=(slot.fast.winding.contains(rms) and slot.energy.value.contains(energy)
                    and dT<1.e-5 and alpha>=slot.fast.alpha-1.e-5)
                audit.append(dict(start=start,sample=n,slot=slot.slot,contained=ok,
                                  thermal_excess_K=max(0.,dT),physical_decay=alpha,lower_decay=slot.fast.alpha))
                if not ok:raise ArithmeticError("An independent continuous trajectory escaped its enclosure.")
    pd.DataFrame(audit).to_csv(OUT/"multiperiod_oracle.csv",index=False)
    # A separate recorded-day propagation retains memory through all 288 slots.
    for width in (0.,1.5,5.):
        cmds=daily_commands(day,0,288,width,0.)
        steps=model.propagate(0,cmds)
        for st in steps:
            if st.finish is not None:
                temp=st.finish.junction()
                thermal.append(dict(width_kW=width,slot=st.slot,low_C=temp.lo.max(),high_C=temp.hi.max()))
    pd.DataFrame(thermal).to_csv(OUT/"daily_temperature_tubes.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        study()
