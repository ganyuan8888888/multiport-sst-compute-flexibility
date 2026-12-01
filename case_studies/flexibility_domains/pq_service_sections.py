"""Conditional P–Q feasibility at a fixed service commitment and feeder time.

The participation set contains all seven nonempty subsets of the three stores.
Each selected bank follows a continuous common participation request between its
scheduled operating point and its actual 15-s power and energy bounds. Extra
participation laws would enlarge this conditional study. The entire registered
job plan, including placement, remains fixed. No geometric hull is taken.
"""
from pq_case_inputs import scheduled_day, POLICY, result as pq_file, reactive_commands
from dataclasses import dataclass
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.ndimage import label
from threadpoolctl import threadpool_limits

from daily_action_sections import StorageWindow, LocalAction, BankThermalState
from electrical import C, CELLS, VDC, FS, R_WIND, device
from frontend import FeederInterface
from inputs import OUT
from mission_waves import MissionWaves
from network import background, sweep
from pcc_joint_replay import FrontEnergyLoop
from region_certificate import history
from sampled_ports import port_derivatives, state_matrices
from thermal import rainflow, relative_range, RTH, RSINK, TAU, TSINK

SLOT = 168
HOLD = 15.
GRID = FeederInterface()
TEMPS = (44., 52., 56., 58., 60., 68., 76., 86.)
BUDGETS = np.array([1.e-6, 1.e-5, 1.e-4, 1.e-3, 1.e-2, 1.e-1, 1.])
HISTORY_BUDGET = 1.e-2
LAYER_BUDGET = 1.e-4
STEPS = np.diff([0., .025, .052, .10, .25, .63, 1.25, 2.5, 5., 7.6, 10., 12.5, 15.])
BITS = np.array([b for b in product((False, True), repeat=3) if any(b)])
RATING = 1250.
WINDING_RATING = np.array([38., 28., 28., 28.])
PEAK_TEMP = 88.


def damage_index(temperature):
    shape = temperature.shape[1:]
    trace = temperature.reshape(len(temperature), -1)
    monotone = (np.min(np.diff(trace, axis=0), axis=0) >= 0) | (np.max(np.diff(trace, axis=0), axis=0) <= 0)
    answer = .5 * relative_range(abs(trace[-1] - trace[0]), .5 * (trace[-1] + trace[0]))
    for i in np.flatnonzero(~monotone):
        cycle = rainflow(trace[:, i])
        answer[i] = np.sum(cycle[:, 2] * relative_range(cycle[:, 0], cycle[:, 1]))
    return answer.reshape(shape)


@dataclass(frozen=True)
class FrontMemory:
    poles: np.ndarray
    sink: float
    ambient: float = 38.

    @property
    def junction(self):
        return self.ambient + self.poles.sum() + self.sink

    def condition(self, temperature):
        if temperature is None:
            return self
        if self.junction-self.ambient < 1.e-9:
            excess=temperature-self.ambient
            return FrontMemory(.58*excess*RTH/RTH.sum(),.42*excess,self.ambient)
        scale = (temperature - self.ambient) / (self.junction - self.ambient)
        return FrontMemory(self.poles * scale, self.sink * scale, self.ambient)

    def replay(self, current, durations, ledger=True):
        current = np.atleast_1d(current)
        poles = np.tile(self.poles, (len(current), 1))
        plate = np.full(len(current), self.sink)
        trace = [np.full(len(current), self.junction)]
        peak = trace[0].copy()
        energy = np.zeros(len(current))
        for dt in durations:
            a, b = np.exp(-dt / TAU), np.exp(-dt / TSINK)
            store = self.ambient + poles @ a + b * plate
            gain = RTH @ (1. - a) + 4. * RSINK * (1. - b)
            endpoint = trace[-1]
            for iteration in range(30):
                watts = device(current, endpoint, GRID.carrier_hz)
                new = store + gain * watts
                if np.max(abs(new - endpoint)) < 2.e-10:
                    break
                endpoint = new
            else:
                raise ArithmeticError("AC semiconductor thermal state failed to converge")
            next_poles = poles * a + watts[:, None] * ((1.-a) * RTH)
            next_plate = plate*b + 4. * RSINK * (1.-b) * watts
            peak = np.maximum(peak, self.ambient + np.maximum(poles,next_poles).sum(1) + np.maximum(plate,next_plate))
            energy += dt * watts
            poles,plate = next_poles,next_plate
            trace.append(new)
        loss = (4.*GRID.cells * energy/sum(durations) + 3.*GRID.series_resistance * current**2)/1000.
        damage = damage_index(np.asarray(trace)) if ledger else None
        return peak,damage,loss,poles,plate


def front_history(day, t):
    mem = FrontMemory(np.zeros_like(TAU), 0.)
    for pg,q,v in zip(day["pg"][:t],day["q"][:t],day["v"][:t,int(day["node"])-1]):
        rms = 1000.*np.hypot(pg,q)/(np.sqrt(3.)*GRID.line_voltage*v)
        _,_,_,poles,sink = mem.replay([rms],[300.],False)
        mem = FrontMemory(poles[0],sink[0])
    return mem


class TaskSpectrum:
    def __init__(self, wave, dt=.02):
        # Retain the first 15 s of the 14:00 measured-gang replay. The experiment
        # uses the registered DC commitments plus this zero-mean periodic excitation.
        self.dt = dt
        self.total = len(wave)
        self.f = np.fft.rfftfreq(len(wave),dt)[1:]
        self.z = np.exp(2j*np.pi*self.f*dt)
        self.phasors = np.fft.rfft(wave-wave.mean(0),axis=0)[1:]
        a,b = FrontEnergyLoop(GRID).matrices()
        k = np.zeros((5,5))
        k[:4,:4],k[:4,4] = a,b
        disc = expm(k*dt)
        mat = self.z[:,None,None]*np.eye(4)-disc[:4,:4]
        gain = np.linalg.solve(mat,np.broadcast_to(disc[:4,4],(len(mat),4))[:,:,None])
        self.grid_gain = self.z*gain[:,0,0]

    def limits(self,load,bat,field):
        a,b = state_matrices(1000*load,1000*bat,field.phase[1:],np.full(3,VDC))
        eig,vec = np.linalg.eig(a)
        inv_b = np.linalg.solve(vec,b[:,:3])
        poles = np.exp(eig*self.dt)
        held = np.expm1(eig*self.dt)/eig
        modal = (self.phasors @ inv_b.T)*held[None,:]*self.z[:,None]/(self.z[:,None]-poles[None,:])
        spec = modal @ vec.T
        energy = spec[:,:3] @ (VDC*C/1000.)
        current = (spec[:,6:9]-spec[:,9:]).sum(1)*VDC/1000.
        dc = current+spec[:,:3] @ ((load-bat)/VDC)+(1.-1/self.z)*energy/self.dt
        point = np.fft.irfft(np.r_[0.+0j,dc*self.grid_gain],n=self.total)
        jvolt,jphi,jv = port_derivatives(field.phase[1:],np.full(3,VDC))
        if np.max(abs(jvolt*VDC/1000.-field.net))>3.e-7:
            raise ArithmeticError("Port Jacobian does not belong to its source operating point")
        vf = np.fft.irfft(np.vstack((np.zeros(3),spec[:,:3])),n=self.total,axis=0)
        return -max(eig.real),point.min(),point.max(),abs(vf).max()


class Participation:
    def __init__(self,day,slot):
        self.load = day["load"][slot]
        self.standing = day["battery"][slot]
        self.store = StorageWindow(day["energy"][slot-1] if slot else np.full(3,100.),self.standing)
        # Invert each of the two SOC inequalities. A subsequent return of power
        # can hide an intermediate excursion when a bank begins on an energy limit.
        eta=np.sqrt(.85)
        rate=np.where(self.standing>=0,self.standing/eta,self.standing*eta)
        after=self.store.energy-rate*(300.-HOLD)/3600.
        lo=np.maximum(self.store.energy-178.,after-178.)*3600./HOLD
        hi=np.minimum(self.store.energy-43.,after-43.)*3600./HOLD
        self.low=np.clip(np.where(lo>=0,lo*eta,lo/eta),-100.,100.)
        self.high=np.clip(np.where(hi>=0,hi*eta,hi/eta),-100.,100.)
        if np.any(self.low>self.high+1.e-7) or not self.store.valid(self.standing):
            raise ArithmeticError("Standing power has no legal 15-second storage instruction")

    def setting(self,mask,u):
        end = self.low if u>=0 else self.high
        command = self.standing + abs(u)*mask*(end-self.standing)
        if not self.store.valid(command):
            raise ArithmeticError("Storage violated the common terminal and intermediate SOC requirement")
        return command


class ActionSweep:
    def __init__(self,day,steps,spectrum,slot=SLOT):
        self.path = Participation(day,slot)
        self.u = np.linspace(-1.,1.,steps)
        self.size = (len(BITS),steps)
        self.rms = np.zeros((*self.size,4))
        self.net = np.zeros(self.size)
        self.eligible = np.zeros(self.size)
        self.transient = np.zeros((*self.size,4))
        cache={}
        for k,bits in enumerate(BITS):
            for j,u in enumerate(self.u):
                command = self.path.setting(bits,u)
                tag = tuple(command.round(11))
                if tag not in cache:
                    field = LocalAction.calculate(self.path.load,command)
                    limits = spectrum.limits(self.path.load,command,field)
                    slack = min(450.-max(abs(field.net)),100.*(.85-max(abs(field.phase))),min(WINDING_RATING-field.rms))
                    cache[tag] = field,limits,slack
                field,limits,slack = cache[tag]
                self.net[k,j] = field.net.sum()
                self.rms[k,j] = field.rms
                self.eligible[k,j] = slack
                self.transient[k,j] = limits

    def thermal(self,memory,initial):
        rms = self.rms.reshape(-1,4)
        bank = BankThermalState.conditioned(memory,len(rms),initial)
        trace=[bank.junction]
        peak=trace[0].copy()
        energy=np.zeros_like(rms)
        for dt in STEPS:
            value,upper,loss = bank.advance(rms,dt)
            peak=np.maximum(peak,upper)
            energy+=dt*loss
            trace.append(value)
        damage=damage_index(np.asarray(trace)).max(1)
        loss=CELLS*(4.*energy.sum(1)/HOLD+(rms*rms)@R_WIND)/1000.
        return self.net+loss.reshape(self.size),peak.max(1).reshape(self.size),damage.reshape(self.size)


class PCCPlane:
    def __init__(self,day,delta_p,delta_q,slot=SLOT,q_values=None,active_range=(0.,1250.)):
        # The whole outer nameplate and the physically attainable positive operating side.
        # Signed net export is possible in other slots; at this slot all feasible service actions import.
        self.p=np.arange(active_range[0],active_range[1]+delta_p*.49,delta_p)
        self.q=np.arange(-1250.,1250.+delta_q*.49,delta_q) if q_values is None else np.atleast_1d(q_values)
        p,q=np.meshgrid(self.p,self.q)
        self.pfield,self.qfield=p,q
        self.shape=p.shape
        self.current=np.empty(p.size)
        self.grid=np.empty(p.size)
        self.voltage=np.empty(p.size)
        self.node=int(day["node"])
        self.mult=float(background()[slot])
        for loc in np.array_split(np.arange(p.size),max(1,p.size//2300)):
            v,branch,_=sweep(self.mult,p.flat[loc],q.flat[loc],self.node)
            self.voltage[loc]=v[:,self.node-1]
            self.current[loc]=1000.*np.hypot(p.flat[loc],q.flat[loc])/(np.sqrt(3.)*GRID.line_voltage*self.voltage[loc])
            self.grid[loc]=np.minimum(np.minimum(v.min(1)-.95,1.05-v.max(1))*1000.,300.-branch.max(1))
        self.current=self.current.reshape(p.shape)
        self.voltage=self.voltage.reshape(p.shape)
        self.grid=self.grid.reshape(p.shape)
        self.rating = np.hypot(p,q)<=RATING+1.e-10
        self.spacing=(delta_p,delta_q)

    def front_table(self,mem):
        amps=np.linspace(0.,max(82.,np.ceil(self.current.max())+1),1801)
        peak,damage,loss,_,_=mem.replay(amps,STEPS)
        return [np.interp(self.current,amps,v) for v in (peak,damage,loss)]

    def ac_at_power(self,desired,field):
        # Evaluate the independent feeder sweep at both dynamic extrema by
        # interpolation within one row of the solved network tensor.
        h=np.clip((desired-self.p[0])/self.spacing[0],0,len(self.p)-1-1.e-10)
        j=np.floor(h).astype(int)
        frac=h-j
        row=np.arange(len(self.q))[:,None]
        return field[row,j]*(1.-frac)+field[row,j+1]*frac


@dataclass
class Projection:
    points: PCCPlane
    actions: ActionSweep
    magnetic_memory: object
    grid_memory: FrontMemory

    def at(self,initial,recovery_guards=None):
        sweep=self.actions
        plane=self.points
        src=self.grid_memory.condition(initial)
        peak_front,damage_front,loss_front=plane.front_table(src)
        site,peak_site,damage_site=sweep.thermal(self.magnetic_memory,initial)
        site_target=plane.pfield-loss_front
        static=np.zeros(plane.shape,bool)
        dynamic=static.copy()
        safe=static.copy()
        minimum=np.full(plane.shape,np.inf)
        witness=np.full(plane.shape,-1,np.int16)
        command=np.full(plane.shape,np.nan)
        control=np.zeros(plane.shape,bool)
        least_decay=np.full(plane.shape,np.inf)
        for i in range(len(BITS)):
            x=site[i]
            retained=np.r_[True,np.diff(x)>1.e-9]
            if np.any(np.diff(x)<-1.e-8):
                raise ArithmeticError("Nonmonotone branch requires split inversion")
            if retained.sum()<2:continue
            def at(values):
                return np.interp(site_target,x[retained],np.asarray(values)[retained])
            available=(site_target>=x[0])&(site_target<=x[-1])
            control|=available
            base=plane.rating & available & (at(sweep.eligible[i])>=0) & (plane.grid>=0) & (plane.current<=GRID.rated_current)
            decay=at(sweep.transient[i,:,0])
            pmin=plane.pfield+at(sweep.transient[i,:,1])
            pmax=plane.pfield+at(sweep.transient[i,:,2])
            valid=base & (decay>=6.)
            for excursion in (pmin,pmax):
                valid&=(plane.ac_at_power(excursion,plane.grid)>=0)
                valid&=(plane.ac_at_power(excursion,plane.current)<=GRID.rated_current)
                valid&=np.hypot(excursion,plane.qfield)<=RATING
                valid&=(excursion>=plane.p[0])&(excursion<=plane.p[-1])
            if recovery_guards is not None:
                # Recovery is integer-valued. Only retain a control interval when both
                # independently evaluated endpoint guards admit all three outages.
                good=recovery_guards[i,retained]
                right=np.searchsorted(x[retained],site_target,side="left").clip(1,len(good)-1)
                valid &= (good[right-1] & good[right])
            hot=valid & (at(peak_site[i])<=PEAK_TEMP) & (peak_front<=PEAK_TEMP)
            used=np.maximum(at(damage_site[i]),damage_front)
            win=hot & (used<minimum)
            minimum[win]=used[win]
            witness[win]=i
            command[win]=at(sweep.u)[win]
            static |=base
            dynamic |=valid
            safe |=hot
            least_decay[valid]=np.minimum(least_decay[valid],decay[valid])
        return dict(control=control,static=static,dynamic=dynamic,temp=safe,damage=minimum,branch=witness,
                    u=command,decay=least_decay,source_peak=peak_front)


def describe(mask,plane):
    components=label(mask,structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))[1]
    # Trapezoidal area of binary point decisions; saved separately for each mesh.
    area=np.trapz(np.trapz(mask.astype(float),plane.p,axis=1),plane.q)
    if not mask.any():
        return (area,components,*[np.nan]*4)
    return area,components,plane.pfield[mask].min(),plane.pfield[mask].max(),plane.qfield[mask].min(),plane.qfield[mask].max()


def run_mesh(delta_p,delta_q,resolution):
    day=scheduled_day()
    signal,_=MissionWaves(POLICY).slot(SLOT)
    frequencies=TaskSpectrum(signal[:int(HOLD/.02)])
    actions=ActionSweep(day,resolution,frequencies)
    plane=PCCPlane(day,delta_p,delta_q)
    mem=history(day,SLOT)
    src=front_history(day,SLOT)
    study=Projection(plane,actions,mem,src)
    maps=[]
    names=[]
    diagnostics=[]
    data={"p":plane.p,"q":plane.q,"bits":BITS,"response_samples":actions.u,"service_load":actions.path.load,
          "pfield_static_slack":plane.grid,"source_current":plane.current,"front_T0":src.junction,
          "wind_T0":mem.ambient+mem.theta.sum(1)+mem.sink,"decay_grid":actions.transient[:,:,0],
          "dynamic_Pexcursion":actions.transient[:,:,1:3],"physics_slack":actions.eligible}
    def save(name,mask):
        names.append(name)
        maps.append(mask.copy())
        diagnostics.append((delta_p,delta_q,resolution,name,*describe(mask,plane)))
    for temp in (None,*TEMPS):
        result=study.at(temp)
        if temp is None:
            save("Rated",plane.rating)
            save("Service",plane.rating & result["control"])
            save("Static",result["static"])
            save("Dynamic",result["dynamic"])
            save("Electrothermal",result["temp"] & (result["damage"]<=LAYER_BUDGET))
            data.update(damage=result["damage"],branch=result["branch"],u=result["u"],temp_only=result["temp"])
            for limit in BUDGETS:
                save(f"Budget {limit:g}",result["damage"]<=limit)
        else:
            save(f"Initial {temp:g}",result["temp"] & (result["damage"]<=HISTORY_BUDGET))
    if any(np.any(b & ~a) for a,b in zip(maps[:4],maps[1:5])):
        raise ArithmeticError("Sequential feasible sets violate pointwise inclusion")
    life=[m for n,m in zip(names,maps) if n.startswith("Budget")]
    if any(np.any(a & ~b) for a,b in zip(life,life[1:])):
        raise ArithmeticError("Increasing a residual budget removed a feasible witness")
    data.update(names=np.asarray(names),masks=np.asarray(maps))
    target=pq_file(f"pq_search_{delta_p:g}kW.npz")
    np.savez_compressed(target,**data)
    return diagnostics


def run():
    rows=[]
    for p,q,n in ((10.,20.,81),(5.,10.,161),(2.5,5.,321)):
        print(f"P-Q mesh {p:g} kW / {q:g} kvar, {n} participation knots",flush=True)
        rows.extend(run_mesh(p,q,n))
    fields=["dP_kW","dQ_kvar","knots","condition","area_kW_kvar","components","Pmin_kW","Pmax_kW","Qmin_kvar","Qmax_kvar"]
    pd.DataFrame(rows,columns=fields).to_csv(pq_file("pq_domain_convergence.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
