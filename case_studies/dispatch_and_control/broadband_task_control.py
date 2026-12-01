"""Broadband fast control for an entire scheduled 300-second task cohort.

The admissible action shifts every server of a communication gang together by an integer
number of 20 ms samples in a periodic steady-window experiment. A whole-group shift preserves
the individual and aggregate work/energy ledgers. Three battery references are optimized on
the measured multichannel record, checked in time, then replayed through the nonlinear bus.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.signal import welch
from threadpoolctl import threadpool_limits
from electrical import B,C,CELLS,FS,VDC,R_WIND,KP,KI,TAUL,TAUS,BusModel
from mission_waves import MissionWaves
from pcc_joint_replay import FrontEnergyLoop,replay_windings
from frontend import FeederInterface
from sampled_ports import loss_factor
from bus_integrator import step_trbdf,actual_phase,njit
from inputs import OUT

@dataclass(frozen=True)
class GangWave:
    job: int
    port: int
    servers: int
    samples: np.ndarray

class MeasuredCohort:
    def __init__(self,method,slot):
        machine=MissionWaves(method)
        self.day=machine.day
        self.slot=slot
        self.dt=machine.dt
        self.n=machine.count
        self.jobs=[]
        self.mean=self.day["load"][slot]
        self.base_battery=self.day["battery"][slot]
        self.initial_energy=self.day["energy"][slot-1] if slot else np.full(3,100.)
        ticks=np.arange(self.n)
        for item in machine.signals[slot]:
            age=slot-item.start
            record=machine.samples[item.record]
            offset=(item.offset+age*self.n)%len(record)
            values=np.zeros(self.n)
            for lag in item.inter_node_lags:
                samples=record[(ticks+offset+lag)%len(record)]*.001
                values+=item.amplitude(age)*(samples-samples.mean())
            self.jobs.append(GangWave(item.origin,item.port,item.servers,values))
        actual=machine.slot(slot)[0]/1000.
        self.base=np.zeros((self.n,3))
        for j in self.jobs:self.base[:,j.port]+=j.samples
        if abs(self.base+self.mean-actual).max()>2e-8:
            raise ArithmeticError("Gang decomposition differs from the operational demand replay.")
        self.freq=np.fft.rfftfreq(self.n,self.dt)
        self.gang_spectra=np.array([np.fft.rfft(j.samples)/self.n for j in self.jobs])
        self.ports=np.array([j.port for j in self.jobs])
        self.base_spectrum=np.fft.rfft(self.base,axis=0)/self.n

    def clocked(self,shifts):
        y=np.zeros_like(self.base)
        for job,shift in zip(self.jobs,shifts):
            if int(shift)!=shift or shift<0 or shift>4:
                raise ValueError("A gang moved outside the 80 ms microscopic scheduling window.")
            y[:,job.port]+=np.roll(job.samples,int(shift))
        if np.max(abs(y.mean(0)-self.base.mean(0)))>1e-10:
            raise ArithmeticError("Task retiming changed its port energy.")
        return y

class StorageLimits:
    def __init__(self,cohort):
        self.base=cohort.base_battery
        self.initial=cohort.initial_energy
        self.dt=cohort.dt
        self.eff=np.sqrt(.85)
        self.power=100.
        self.slew=400.
        self.low=0.
        self.high=200.

    def energy(self,command):
        total=self.base+command
        step=np.where(total>=0,total/self.eff,total*self.eff)*self.dt/3600.
        return self.initial-np.cumsum(step,axis=0)

    def guards(self,u):
        total=self.base+u
        # Boundary slew includes the wrap in this periodic record.
        v=(u-np.roll(u,1,axis=0))/self.dt
        soc=self.energy(u)
        return np.r_[self.power-np.max(abs(total),axis=0),
                     self.slew-np.max(abs(v),axis=0),soc.min(axis=0)-self.low,self.high-soc.max(axis=0)]

    def admissible(self,u):
        if np.min(self.guards(np.zeros_like(u))) < -1.e-6:
            raise ValueError("Scheduled battery is outside the physical capacity.")
        if self.guards(u).min()>=-1e-9:return u,1.
        lower=0.;upper=1.
        for _ in range(40):
            mid=.5*(lower+upper)
            if self.guards(mid*u).min()>=0:lower=mid
            else:upper=mid
        return lower*u,lower

class SampledGridBus:
    def __init__(self,m,dt):
        self.m=m
        self.dt=dt
        n=m.A.shape[0]
        full=np.zeros((n+6,n+6))
        full[:n,:n]=m.A;full[:n,n:]=m.B*1000.
        exact=expm(dt*full)
        self.ad=exact[:n,:n]
        self.bd=exact[:n,n:]
        self.front=FrontEnergyLoop(FeederInterface())
        # For endpoint observations use the stored capacitor energy and the actual filtered PSU/BES currents.
        self.cdc=np.zeros(12)
        self.cdc[:3]=(m.x[6:9]-m.x[9:12])/1000.
        self.cdc[6:9]=VDC/1000.
        self.cdc[9:12]=-VDC/1000.

    def response(self,f):
        z=np.exp(2j*np.pi*f*self.dt)
        # y[k] is measured after advancing through the held sample k.
        x=z*np.linalg.solve(z*np.eye(12)-self.ad,self.bd)
        G=self.front.gains([f])[0]
        delta_energy=(VDC*C/1000.)@x[:3]
        voltage=x[:3]
        dc=self.cdc@x+(1.-1/z)*delta_energy/self.dt
        copper=loss_factor(self.m,max(.003,f),R_WIND,orders=63)*1000.
        return voltage,copper,dc*G

class SpectrumFeedback:
    def __init__(self,cohort):
        self.src=cohort
        self.freq=cohort.freq
        self.hardware=StorageLimits(cohort)
        self.m=BusModel(cohort.mean*1000.,cohort.base_battery*1000.)
        self.plant=SampledGridBus(self.m,cohort.dt)
        support=np.unique(np.r_[self.freq[1],np.geomspace(self.freq[1],self.freq[-1],194),self.freq[-1]])
        material=np.empty((len(support),6,6),complex)
        for i,f in enumerate(support):material[i]=self.metric(f)
        self.gram=np.zeros((len(self.freq),6,6),complex)
        for i,j in product(range(6),repeat=2):
            g=material[:,i,j]
            self.gram[1:,i,j]=np.interp(np.log(self.freq[1:]),np.log(support),g.real)
            self.gram[1:,i,j]+=1j*np.interp(np.log(self.freq[1:]),np.log(support),g.imag)
        # Interpolation is a convex combination of Hermitian positive semidefinite metrics.
        self.gram[0]=0.
        self.gram[-1]=self.gram[-1].real
        self.norm_errors=[]
        for k in np.linspace(1,len(self.freq)-2,32).astype(int):
            fully=self.metric(self.freq[k])
            self.norm_errors.append(np.linalg.norm(fully-self.gram[k])/max(np.linalg.norm(fully),1e-12))
        identity=np.eye(3)[None,:,:]
        # Cost penalizes energy throughput and the derivative of the reference by fixed design scales.
        penalty=.030**2+(2*np.sin(np.pi*self.freq*cohort.dt)/(cohort.dt*175.))**2
        self.reg=self.gram[:,3:,3:]+identity*penalty[:,None,None]
        self.gain=-np.linalg.solve(self.reg,self.gram[:,3:,:3])
        self.zero=np.zeros_like(cohort.base_spectrum)
        self.marginal=self.gram[:,:3,:3]+self.gram[:,:3,3:]@self.gain
        self.n=cohort.n
        self.weights=np.full(len(self.freq),2.);self.weights[[0,-1]]=1.

    def metric(self,f):
        voltage,cu,pcc=self.plant.response(f)
        # Design nominals of 0.10 V bus ripple, 2 kW incremental grid power, 1 W incremental copper.
        K=voltage.conj().T@voltage/.1**2+cu.conj().T@cu
        K+=np.outer(pcc.conj(),pcc)/2.**2
        return .5*(K+K.conj().T)

    def apply(self,z):
        fourier=np.einsum("fij,fj->fi",self.gain,z)
        fourier[0]=0.;fourier[-1]=fourier[-1].real
        u=np.fft.irfft(self.n*fourier,n=self.n,axis=0)
        return self.hardware.admissible(u)

    def optimize_timing(self,storage):
        metric=self.marginal if storage else self.gram[:,:3,:3]
        src=self.src
        order=np.argsort([-np.mean(q.samples**2) for q in src.jobs],kind="stable")
        shifts=np.zeros(len(src.jobs),dtype=int)
        current=src.base_spectrum.copy()
        options=np.exp(-2j*np.pi*self.freq[:,None]*src.dt*np.arange(5)[None,:])
        history=[]
        def loss(y):
            return float(np.einsum("f,fi,fij,fj->",self.weights,y.conj(),metric,y,optimize=True).real)
        previous=loss(current)
        for epoch in range(20):
            changed=0
            for j in order:
                p=src.ports[j];spec=src.gang_spectra[j]
                baseline=current[:,p]-spec*options[:,shifts[j]]
                rest=current.copy();rest[:,p]=baseline
                grad=np.einsum("fj,fj->f",metric[:,p,:],rest)
                diff=2*np.real((self.weights*spec.conj()*grad)@options.conj())
                k=int(np.argmin(diff))
                if diff[k]<diff[shifts[j]]-1.e-13:
                    current[:,p]=baseline+spec*options[:,k]
                    shifts[j]=k;changed+=1
            val=loss(current)
            if val>previous+1.e-9:raise ArithmeticError("A feasible gang timing move increased its cost.")
            history.append((epoch+1,changed,val));previous=val
            if not changed:break
        wave=src.clocked(shifts)
        if abs(current-np.fft.rfft(wave,axis=0)/self.n).max()>2e-8:
            raise ArithmeticError("Delay operators disagree with the time-domain replay.")
        return wave,shifts,history

@njit(cache=True)
def chronological_bus(x0,load,battery,feed,dt,nstep):
    gain=-CELLS*B/(2.*np.pi*FS)
    state=x0.copy()
    scratch=np.empty((3,12));work=np.empty((14,3))
    saved=np.zeros((len(load),12));angle=np.zeros((len(load),3))
    for i in range(len(load)):
        for k in range(nstep):
            steps=step_trbdf(state,load[i],battery[i],feed,dt/nstep,scratch,work,gain)
            if steps<0:raise ValueError("Nonlinear fast battery reference failed on a held interval.")
        saved[i]=state
        actual_phase(state,feed,angle[i])
    return saved,angle

def audit_step(model,wave,bat,dt):
    n=18
    coarse,_=chronological_bus(model.x,wave[:n],bat[:n],model.phi,dt,8)
    fine,_=chronological_bus(model.x,wave[:n],bat[:n],model.phi,dt,16)
    reference=[]
    prior=model.x.copy()
    for p,s in zip(wave[:n],bat[:n]):
        excite=np.r_[p-model.p,s-model.s]
        result=solve_ivp(lambda t,x:model.rhs(t,x,lambda _:excite),(0.,dt),prior,
                         method="DOP853",rtol=3e-10,atol=2e-11,max_step=dt/8.)
        if not result.success:raise ArithmeticError(result.message)
        prior=result.y[:,-1].copy()
        reference.append(prior)
    truth=np.array(reference)
    return np.max(abs(coarse[:,:3]-truth[:,:3])),np.max(abs(fine[:,:3]-truth[:,:3]))

def replay_full(src,feedback,label,wave,compensate,command=None,substeps=8):
    if command is not None:
        u=np.asarray(command,float);scale=1.
        if u.shape!=wave.shape or not np.all(np.isfinite(u)):
            raise ValueError("Fast battery command has the wrong physical dimensions")
    elif compensate:u,scale=feedback.apply(np.fft.rfft(wave,axis=0)/len(wave))
    else:u,scale=np.zeros_like(wave),1.
    model=feedback.m
    load=(wave+src.mean)*1000.
    bat=(u+src.base_battery)*1000.
    y,phi=chronological_bus(model.x,load,bat,model.phi,src.dt,substeps)
    errors=audit_step(model,load,bat,src.dt)
    v=np.c_[np.full(len(y),VDC),y[:,:3]]
    angles=np.c_[np.zeros(len(phi)),phi]
    rms=replay_windings(angles,v[:,1:])
    pdc=(CELLS*(-B[0,1:]*VDC*v[:,1:]*phi*(1.-abs(phi)/np.pi)).sum(1)/(2*np.pi*FS))/1000.
    copper=CELLS*(rms**2@R_WIND)/1000.
    site=pdc+copper
    t=(np.arange(len(pdc))+1)*src.dt
    delta=site-site.mean()
    ac=feedback.plant.front.record(t,delta)
    energy=feedback.hardware.energy(u)
    selected=t>=2.
    ripple=y[:,:3]-VDC
    band=[]
    f,ps=welch(ac[selected,0],fs=1/src.dt,nperseg=2048,noverlap=1536)
    for low,high in ((.25,1.5),(1.5,4.5),(4.5,10.)):
        sel=(f>=low)&(f<high);band.append(float(np.sum(ps[sel])*(f[1]-f[0])))
    guards=feedback.hardware.guards(u)
    if guards.min()<-1e-6:raise ArithmeticError("Battery replay outside the admissible envelope.")
    decay=[]
    for ix in np.array_split(np.arange(len(t)),60):
        local=BusModel(load[ix].mean(0),bat[ix].mean(0))
        decay.append(local.alpha)
    summary=dict(control=label,pcc_sd_kW=np.std(ac[selected,0]),pcc_p2p_kW=np.ptp(ac[selected,0]),
                 bus_sd_V=np.sqrt(np.mean(np.var(ripple[selected],axis=0))),bus_p2p_V=np.max(np.ptp(ripple[selected],axis=0)),
                 winding_sd_A=np.sqrt(np.mean(np.var(rms[selected],axis=0))),minimum_decay_s=min(decay),
                 power_guard_kW=guards[:3].min(),slew_guard_kW_s=guards[3:6].min(),minimum_energy_kWh=energy.min(),
                 maximum_energy_kWh=energy.max(),command_scale=scale,coarse_error_V=errors[0],fine_error_V=errors[1],
                 band_low_kW2=band[0],band_mid_kW2=band[1],band_high_kW2=band[2],
                 interpolation_relative=max(feedback.norm_errors))
    record=dict(load=wave,pcc=ac[:,0],mean_site_kW=float(site.mean()),voltage=ripple,winding=rms,battery=u,energy=energy,grid_energy_kJ=-ac[:,1],
                decay=np.array(decay),frequency=f,psd_kW2_Hz=ps)
    return summary,record

def analyze(tag="M4",prefix=""):
    src=MeasuredCohort(tag,168)
    feedback=SpectrumFeedback(src)
    clock=np.arange(src.n)*src.dt+src.dt
    store={"time":clock,"nominal_kW":src.mean,"ports":src.ports}
    results=[]
    audit=[]
    for tag,timing,storage in [("Uncontrolled",False,False),("Timing",True,False),("Storage",False,True),("Joint",True,True)]:
        if timing:
            wave,shifts,convergence=feedback.optimize_timing(storage)
            for epoch,changed,score in convergence:audit.append((tag,epoch,changed,score))
        else:
            wave=src.base
            shifts=np.zeros(len(src.jobs),dtype=int)
        result,record=replay_full(src,feedback,tag,wave,storage)
        result.update(shifted_groups=int((shifts!=0).sum()),total_groups=len(shifts))
        results.append(result)
        store[tag+"_shifts"]=shifts
        for key,value in record.items():store[tag+"_"+key]=value
        print(tag,result["pcc_sd_kW"],result["coarse_error_V"],flush=True)
    np.savez_compressed(OUT/(prefix+"broadband_mission_control.npz"),**store)
    pd.DataFrame(results).to_csv(OUT/(prefix+"broadband_mission_metrics.csv"),index=False)
    pd.DataFrame(audit,columns=["control","pass_index","changed_groups","predicted_cost"]).to_csv(OUT/(prefix+"broadband_timing_passes.csv"),index=False)
if __name__=="__main__":
    with threadpool_limits(1):analyze()
