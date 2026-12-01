"""Constrained full-record storage recourse at the installed headroom settings in R06(c).

Solve a periodic three-actuator quadratic problem against measured complex spectra.
Primal splitting enforces command limits and the periodic ramp at every sample.
Each solution then passes the nonlinear bus, chronological energy and slew checks.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort, SpectrumFeedback, chronological_bus
from inputs import OUT


@dataclass(frozen=True)
class ActuationEnvelope:
    lower: np.ndarray
    upper: np.ndarray
    slew_per_sample: np.ndarray
    dt: float
    initial_energy: np.ndarray
    base: np.ndarray

    @classmethod
    def create(cls, src, allowance):
        lower=np.maximum(-allowance,-100.-src.base_battery)
        upper=np.minimum(allowance,100.-src.base_battery)
        if np.any(lower>0.) or np.any(upper<0.):
            raise ArithmeticError("The standby point is outside the installed envelope")
        return cls(lower,upper,np.full(3,400.*src.dt),src.dt,src.initial_energy,src.base_battery)

    def clip(self, commands):
        return np.clip(commands,self.lower,self.upper)

    def clip_difference(self, increment):
        return np.clip(increment,-self.slew_per_sample,self.slew_per_sample)

    def energy(self, commands):
        actual=self.base+commands
        factor=np.sqrt(.85)
        delta=np.where(actual>=0,actual/factor,actual*factor)
        return self.initial_energy - np.cumsum(delta,axis=0)*self.dt/3600.

    def margins(self, commands):
        lo=(commands-self.lower).min()
        hi=(self.upper-commands).min()
        difference=commands-np.roll(commands,1,axis=0)
        slew=(self.slew_per_sample-abs(difference)).min()
        energy=self.energy(commands)
        return np.array([lo,hi,slew,energy.min(),200.-energy.max()])

    def tighten(self, commands):
        # Scale only by the numerical feasibility tolerance if a converged split
        # retains sub-watt edge residuals, preserving zero-mean and phase.
        if self.margins(commands).min()>=0.:
            return commands,1.
        low=0.;high=1.
        for _ in range(45):
            mid=(low+high)/2.
            if self.margins(mid*commands).min()>=-1.e-12:
                low=mid
            else:
                high=mid
        return low*commands,low


@dataclass
class SplitVariables:
    act: np.ndarray
    difference: np.ndarray
    multiplier_act: np.ndarray
    multiplier_difference: np.ndarray

    @classmethod
    def initial(cls, command, envelope):
        projected=envelope.clip(command)
        delta=projected-np.roll(projected,1,axis=0)
        ramp=envelope.clip_difference(delta)
        return cls(projected,ramp,np.zeros_like(command),np.zeros_like(command))

    def project(self,u,limits):
        du=u-np.roll(u,1,axis=0)
        z=limits.clip(u+self.multiplier_act)
        w=limits.clip_difference(du+self.multiplier_difference)
        primal=max(abs(u-z).max(),abs(du-w).max())
        # D^T g = g[n] - g[n+1] for the cyclic backward difference.
        s1=z-self.act
        s2=w-self.difference
        dual=np.max(abs(s1+s2-np.roll(s2,-1,axis=0)))
        self.multiplier_act+=u-z
        self.multiplier_difference+=du-w
        self.act=z;self.difference=w
        return primal,dual


class SpectralBoxRecourse:
    def __init__(self,feedback,load):
        self.src=feedback.src
        self.n=self.src.n
        self.load=load
        self.z=np.fft.rfft(load,axis=0)
        self.K=feedback.reg.copy()
        self.K=.5*(self.K+self.K.conj().swapaxes(1,2))
        self.cross=np.einsum("fij,fj->fi",feedback.gram[:,3:,:3],self.z)
        self.gradient_symbol=1.-np.exp(-2j*np.pi*np.fft.rfftfreq(self.n))
        self.adjoint=self.gradient_symbol.conj()
        self.weights=np.full(len(self.z),2.);self.weights[[0,-1]]=1.
        self.rho=.55
        identity=np.eye(3)[None,:,:]
        diagonal=self.rho*(1.+abs(self.gradient_symbol)**2)
        self.inverse=np.linalg.inv(self.K+diagonal[:,None,None]*identity)
        if np.min(np.linalg.eigvalsh(self.K))<-1.e-7:
            raise ArithmeticError("Storage objective is not positive semidefinite")

    def quadratic(self,u):
        U=np.fft.rfft(u,axis=0)
        part=np.einsum("fi,fij,fj->f",U.conj(),self.K,U).real
        cross=2.*np.einsum("fi,fi->f",U.conj(),self.cross).real
        return float(self.weights@(part+cross)/self.n**2)

    def solve(self,limits):
        free=np.linalg.solve(self.K[1:],-self.cross[1:])
        initial=np.zeros_like(self.z)
        initial[1:]=free;initial[-1]=initial[-1].real
        state=SplitVariables.initial(np.fft.irfft(initial,n=self.n,axis=0),limits)
        checks=[]
        for iteration in range(1,1401):
            a=np.fft.rfft(state.act-state.multiplier_act,axis=0)
            w=np.fft.rfft(state.difference-state.multiplier_difference,axis=0)
            rhs=self.rho*(a+self.adjoint[:,None]*w)-self.cross
            frequency=np.einsum("fij,fj->fi",self.inverse,rhs)
            frequency[0]=0.
            frequency[-1]=frequency[-1].real
            command=np.fft.irfft(frequency,n=self.n,axis=0)
            residual,dual=state.project(command,limits)
            if iteration==1 or iteration%10==0:
                checks.append((iteration,residual,self.rho*dual,self.quadratic(command)))
            if residual<2.e-4 and self.rho*dual<2.e-4:
                break
        if residual>.015 or self.rho*dual>.012:
            raise ArithmeticError(("Storage split did not converge",iteration,residual,self.rho*dual))
        command,tightening=limits.tighten(command)
        if limits.margins(command).min()<-2.e-8 or np.max(abs(command.mean(axis=0)))>2.e-9:
            raise ArithmeticError("A tightened storage command violates the temporal enclosure")
        if self.quadratic(command)>self.quadratic(np.zeros_like(command))+1.e-8:
            raise ArithmeticError("Feasible idle recourse beats the reported solution")
        checks.append((iteration,residual,self.rho*dual,self.quadratic(command)))
        return command,np.array(checks),tightening


def run(tag="M4",prefix=""):
    src=MeasuredCohort(tag,168)
    feedback=SpectrumFeedback(src)
    with np.load(OUT/(prefix+"broadband_mission_control.npz")) as prior:
        shifts=prior["Joint_shifts"]
        load=src.clocked(shifts)
        if abs(load-prior["Joint_load"]).max()>1.e-9:
            raise ArithmeticError("The joint control did not have the same gang-lock schedule")
    optimizer=SpectralBoxRecourse(feedback,load)
    store={"time":(np.arange(src.n)+1)*src.dt,"load":load,"shifts":shifts}
    evidence=[]
    primal=feedback.m
    for cap in (2.5,7.5,15.):
        limits=ActuationEnvelope.create(src,cap)
        u,checks,scale=optimizer.solve(limits)
        y,_=chronological_bus(primal.x,1000.*(load+src.mean),1000.*(u+src.base_battery),primal.phi,src.dt,8)
        if not np.isfinite(y).all():
            raise ArithmeticError("Nonlinear DC bus recourse failed after constrained optimization")
        label=str(cap)
        store[label+"_command"]=u
        store[label+"_net"]=(load-u).sum(axis=1)
        store[label+"_bus"]=y[:,:3]-800.
        store[label+"_iterations"]=checks
        guards=limits.margins(u)
        evidence.append((cap,int(checks[-1,0]),checks[-1,1],checks[-1,2],scale,*guards,
                         np.std(store[label+"_net"]),np.std(store[label+"_bus"][:,1])))
        print(label,checks[-1,:3],flush=True)
    np.savez_compressed(OUT/(prefix+"headroom_spectral_replay.npz"),**store)
    names=["headroom_kW","iterations","primal_kW","dual","tightening","power_lo_slack","power_hi_slack",
           "slew_slack_kW","energy_low_margin_kWh","energy_high_margin_kWh","net_sd_kW","bus_B_sd_V"]
    pd.DataFrame(evidence,columns=names).to_csv(OUT/(prefix+"headroom_replay_checks.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
