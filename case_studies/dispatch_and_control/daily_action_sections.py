"""Chronological projections of deliverable active power at a specified reactive command.

This is an enumerated operational subset: same-hardware gang moves, bounded battery
participation and voltage-dependent AC current headroom. Every reported endpoint is a
realized action. The band is a display envelope and does not certify its whole interior.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import read_plan
from dispatch import base
from electrical import CELLS, R_WIND, VDC, device, exact_cycle, flow_phi
from frontend import FeederInterface
from inputs import OUT
from network import background, sweep
from region_certificate import history
from sampled_ports import state_matrices
from thermal import RTH, RSINK, TAU, TSINK, rainflow, relative_range


EFFIC = np.sqrt(.85)
DT = 15.
WINDOW = 300.
GRID = FeederInterface()
HOT = 88.
T_INITIAL = (44.,60.,76.,86.)
BUDGETS = (1.e-6,1.e-4,1.e-2)
FLOOR_I = np.array([38.,28.,28.,28.])


@dataclass(frozen=True)
class GangAction:
    job: int
    port: int
    start: int
    load: np.ndarray


class CommittedJobs:
    def __init__(self, day, method="M4"):
        self.day = day
        self.jobs = read_plan(method)
        self.active = base()[3]

    @staticmethod
    def duty(job, start, t):
        age = t-start
        return job.duty(age)*job.servers if 0<=age<job.duration else 0.

    def action_set(self, t):
        gross=self.day["load"][t]
        unchanged=GangAction(-1,-1,-1,gross.copy())
        options=[unchanged]
        for job in self.jobs:
            first=job.release
            latest=min(288-job.duration, first+job.slack)
            if t<first or t>=latest+job.duration:
                continue
            # A job already started before this decision can continue on its original port.
            if job.start_slot<t:
                continue
            seat=self.day["seats"].copy()
            planned=slice(job.start_slot,job.stop_slot)
            seat[planned,job.port]-=job.servers
            # Keep an H100 task on H100, and a B200 task on B200 for this fast experiment.
            banks=(0,2) if job.port in (0,2) else (1,)
            for dest,start in product(banks,range(max(first,t),latest+1)):
                if (dest,start)==(job.port,job.start_slot):
                    continue
                if np.max(seat[start:start+job.duration,dest])+job.servers>24:
                    continue
                trial=gross.copy()
                trial[job.port]-=self.duty(job,job.start_slot,t)*self.active[job.port]
                trial[dest]+=self.duty(job,start,t)*self.active[dest]
                options.append(GangAction(job.index,dest,start,trial))
        # Dispatch evaluates the standing command and the two extremal legal
        # single-gang adjustments in aggregate demand, with deterministic ties.
        pick=[unchanged,min(options,key=lambda pt:pt.load.sum()),max(options,key=lambda pt:pt.load.sum())]
        retained=[]
        for action in pick:
            if not any(np.allclose(action.load,q.load,rtol=0,atol=1.e-10) for q in retained):
                retained.append(action)
        return retained


class StorageWindow:
    def __init__(self, energy, scheduled):
        self.energy=np.array(energy)
        self.scheduled=np.array(scheduled)

    @staticmethod
    def step(energy, p, seconds):
        return energy - np.where(p>=0,p/EFFIC,p*EFFIC)*seconds/3600.

    def after_return(self,command):
        end=self.step(self.energy,command,DT)
        return self.step(end,self.scheduled,WINDOW-DT)

    def candidate(self,r):
        # Test power/energy at the end of the 15-s instruction and under
        # the scheduled battery reference for the rest of its five-minute slot.
        limit=np.full(3,-100. if r>0. else 100.)
        delta=limit-self.scheduled
        for j in range(3):
            check=self.after_return(limit)[j]
            if 43.-1.e-8<=check<=178.+1.e-8:
                continue
            low=0.;high=1.
            for _ in range(31):
                mid=(low+high)/2.
                cand=self.scheduled.copy();cand[j]+=mid*delta[j]
                state=self.after_return(cand)[j]
                if 43.-1.e-8<=state<=178.+1.e-8:low=mid
                else:high=mid
            delta[j]*=low
        return self.scheduled+abs(r)*delta

    def valid(self,p):
        middle=self.step(self.energy,p,DT)
        end=self.after_return(p)
        return (np.min([middle,end])>=43.-2.e-7 and np.max([middle,end])<=178.+2.e-7
                and np.max(abs(p))<=100.+1.e-8)


@dataclass(frozen=True)
class LocalAction:
    net: np.ndarray
    rms: np.ndarray
    phase: np.ndarray
    decay: float

    @classmethod
    def calculate(cls,gross,bat):
        net=gross-bat
        phase=flow_phi(net*1000.)
        rms=exact_cycle(phase/(2*np.pi),np.full(4,VDC))[1]
        a,_=state_matrices(1000.*gross,1000.*bat,phase[1:],np.full(3,VDC))
        decay=-np.max(np.linalg.eigvals(a).real)
        return cls(net,rms,phase,float(decay))


@dataclass
class BankThermalState:
    theta: np.ndarray
    sink: np.ndarray
    ambient: float=38.

    @classmethod
    def conditioned(cls, memory, count, initial=None):
        pole=memory.theta.copy()
        plate=float(memory.sink)
        if initial is not None:
            excess=max((pole.sum(axis=1)+plate).max(),0.)
            if excess<=1.e-9:
                # At cold start the recorded state has no prior pole fractions.
                pole=np.tile(.58*(initial-38.)*RTH/RTH.sum(),(4,1))
                plate=.42*(initial-38.)
            else:
                mul=(initial-38.)/excess
                pole*=mul;plate*=mul
        return cls(np.broadcast_to(pole,(count,*pole.shape)).copy(),np.full(count,plate))

    @property
    def junction(self):
        return self.ambient+self.theta.sum(axis=2)+self.sink[:,None]

    def advance(self,rms,seconds):
        a=np.exp(-seconds/TAU)
        b=np.exp(-seconds/TSINK)
        start=self.junction
        endpoint=start.copy()
        for iteration in range(25):
            loss=device(rms,endpoint)
            next_theta=self.theta*a+loss[:,:,None]*((1.-a)*RTH)
            next_sink=self.sink*b+4*RSINK*(1.-b)*loss.sum(axis=1)
            target=self.ambient+next_theta.sum(axis=2)+next_sink[:,None]
            if np.max(abs(endpoint-target))<3.e-10:
                break
            endpoint=target
        else:
            raise ArithmeticError("Temperature-dependent losses did not converge")
        conservative=self.ambient+np.maximum(self.theta,next_theta).sum(axis=2)+np.maximum(self.sink,next_sink)[:,None]
        self.theta=next_theta;self.sink=next_sink
        return target,conservative,loss


def finite_excursion(trace):
    # At most two distinct heat segments; use exactly the mission rainflow
    # implementation for all turns, including cooldown and the terminal half-cycle.
    out=np.empty(trace.shape[1:])
    for i,j in np.ndindex(out.shape):
        cycles=rainflow(trace[:,i,j])
        out[i,j]=np.sum(relative_range(cycles[:,0],cycles[:,1])*cycles[:,2]) if len(cycles) else 0.
    return out


def heat_candidates(memory,initial,fields,return_rms,baseline_index):
    total=len(fields)
    state=BankThermalState.conditioned(memory,total,initial)
    peak=state.junction.copy()
    trace=[peak.copy()]
    rms=np.array([pt.rms for pt in fields])
    for delta in (.10,.90,4.,10.):
        end,upper,loss=state.advance(rms,delta)
        peak=np.maximum(peak,upper)
        trace.append(end)
    supply=np.array([pt.net.sum() for pt in fields])+CELLS*((rms*rms)@R_WIND+4*loss.sum(axis=1))/1000.
    for seconds in (5.,25.,75.,180.):
        end,upper,_=state.advance(return_rms,seconds)
        peak=np.maximum(peak,upper)
        trace.append(end)
    damage=finite_excursion(np.stack(trace))
    extra=np.maximum(0.,damage-damage[baseline_index]).sum(axis=1)
    if extra[baseline_index]!=0. or np.max(peak[baseline_index])>HOT+.01:
        raise ArithmeticError("Reference action is outside its conditioned thermal state")
    return peak.max(axis=1),extra,supply


def ac_conditions(net_power,q,background_load,node):
    # Couple the AC converter loss to its actual RMS current and local feeder voltage.
    pg=net_power.copy()
    reference=np.broadcast_to(q,pg.shape)
    for iteration in range(18):
        voltage,branch,_=sweep(background_load,pg,reference,node)
        current=np.hypot(pg,reference)*1000./(np.sqrt(3.)*GRID.line_voltage*voltage[:,node-1])
        # At the front end use the declared rated-temperature switch-loss envelope.
        dissipation=4.*GRID.cells*device(current,HOT,GRID.carrier_hz)+3*GRID.series_resistance*current**2
        new_pg=net_power+dissipation/1000.
        if np.max(abs(new_pg-pg))<2.e-8:
            break
        pg=new_pg
    else:
        raise ArithmeticError("Grid current and front-end loss failed to close")
    valid=(voltage.min(axis=1)>=.95)&(voltage.max(axis=1)<=1.05)&(branch.max(axis=1)<=300.)
    valid&=current<=GRID.rated_current+1.e-6
    return valid,pg,current,voltage.min(axis=1),branch.max(axis=1)


def one_time(slot):
    with threadpool_limits(1):
        day=dict(np.load(OUT/"day_M4.npz"))
        support=pd.read_csv(OUT/"robust_admission_cells.csv").set_index("slot")
        q=float(support.loc[slot,"q_kvar"])
        mem=history(day,slot)
        scheduled=day["battery"][slot]
        storage=StorageWindow(day["energy"][slot-1] if slot else np.full(3,100.),scheduled)
        options=CommittedJobs(day).action_set(slot)
        factors=np.linspace(-1.,1.,65)
        bats=[storage.candidate(k) for k in factors]
        fields=[];actions=[];revert=[]
        for action in options:
            back=LocalAction.calculate(action.load,scheduled)
            for j,(ratio,bat) in enumerate(zip(factors,bats)):
                if not storage.valid(bat):continue
                pt=LocalAction.calculate(action.load,bat)
                actions.append((action.job,action.port,action.start,ratio,*bat))
                fields.append(pt);revert.append(back.rms)
        nominal=next(i for i,c in enumerate(actions) if c[0]==-1 and abs(c[3])<1.e-10)
        net=np.array([x.net.sum() for x in fields])
        amp=np.array([x.rms for x in fields])
        static=(np.max(np.abs(np.stack([x.phase for x in fields])),axis=1)<=.85)&(amp<=FLOOR_I).all(axis=1)
        static&=np.max(abs(np.stack([x.net for x in fields])),axis=1)<=450.
        dyn=np.array([x.decay for x in fields])>=6.
        bg=background()[slot];node=int(day["node"])
        observations=[];summary=[]
        rated=np.hypot(net,q)<=1250.
        def collect(group,level,flag):
            good=np.where(flag)[0]
            low=good[np.argmin(net[good])] if len(good) else None
            high=good[np.argmax(net[good])] if len(good) else None
            summary.append((slot,group,level,net[nominal],q,
                            net[low] if low is not None else np.nan,net[high] if high is not None else np.nan,
                            len(good),len(fields),bool(flag[nominal]),low,high))
        for init in (None,*T_INITIAL):
            peak,damage,pre=heat_candidates(mem,init,fields,np.asarray(revert),nominal)
            ac,pg,amps,vmin,imax=ac_conditions(pre,q,bg,node)
            ok=rated&static&ac&dyn&(peak<=HOT+1.e-6)
            if init is None:
                collect("layer","Rated",rated)
                collect("layer","Electrical",rated&static&ac)
                collect("layer","Dynamic",rated&static&ac&dyn)
                collect("layer","Thermal",ok)
                for b in BUDGETS:
                    collect("budget",f"{b:g}",ok&(damage<=b+2.e-13))
            else:
                collect("history",f"{init:g}",ok&(damage<=BUDGETS[1]+2.e-13))
            for i,(v,command) in enumerate(zip(fields,actions)):
                observations.append((slot,init if init is not None else -1.,i,*command,net[i],q,pg[i],
                                     amps[i],vmin[i],imax[i],amp[i].max(),v.decay,peak[i],damage[i],
                                     rated[i],static[i],ac[i],ok[i]))
        return summary,observations


def run():
    summaries=[];details=[]
    with ProcessPoolExecutor(4) as pool:
        for s,d in pool.map(one_time,range(0,288,6),chunksize=2):
            summaries.extend(s);details.extend(d)
    frame=pd.DataFrame(summaries,columns=["slot","section","level","schedule_kW","Q_kvar","lower_kW","upper_kW",
                                         "accepted","evaluated","nominal_ok","lower_action","upper_action"])
    data=pd.DataFrame(details,columns=["slot","T_initial","action","job","destination","start","response",
                                      "battery_A","battery_B","battery_C","net_kW","Q_kvar","Pgrid_kW",
                                      "front_A","Vmin","branch_max_A","winding_max_A","decay_s","peak_C",
                                      "incremental_damage","rated","converter_static","grid_ok","thermal_dynamic_ok"])
    if not frame.nominal_ok.all():
        print(frame.loc[~frame.nominal_ok,["slot","section","level"]].to_string(index=False))
    for rows in frame.itertuples():
        if not rows.accepted:continue
        ini=float(rows.level) if rows.section=="history" else -1.
        subset=data[(data.slot==rows.slot)&(data.T_initial==ini)].set_index("action")
        endpoints=subset.loc[[int(rows.lower_action),int(rows.upper_action)],"net_kW"].to_numpy()
        if not np.allclose(endpoints,[rows.lower_kW,rows.upper_kW]):
            raise ArithmeticError("Published envelope lacks a realizable endpoint")
    data.to_csv(OUT/"chronological_action_witnesses.csv",index=False)
    frame.to_csv(OUT/"chronological_flexibility_sections.csv",index=False)


if __name__ == "__main__":
    run()
