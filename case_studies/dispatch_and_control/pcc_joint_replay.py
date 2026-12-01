"""Matched fast-control ablations with common three-frequency task phasors, equipment and budgets.
Exact ZOH front-end transfer includes the current loop, filtered stored energy and PI state.
Independent time-domain replay closes the nonlinear QAB PI and observes individual switching cycles.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.signal import stft
from stack_emt import njit
from threadpoolctl import threadpool_limits
from electrical import BusModel,R_WIND,VDC,CELLS,terminal,KP,KI,device
from frontend import FeederInterface
from sampled_ports import loss_factor
from carrier_envelope import magnetic_cycle
from inputs import OUT

@dataclass
class FrontEnergyLoop:
    interface: FeederInterface

    def matrices(self):
        wg=2*np.pi*self.interface.grid_loop_hz
        we=2*np.pi*self.interface.energy_loop_hz
        wf=2*np.pi*12.
        # States in kW, kJ, kJ, kW. Power demand is the high-frequency link
        # withdrawal. Feedforward at the 14:00 scheduled point is fixed.
        A=np.array([[-wg,0.,wg*np.sqrt(2)*we,wg],[-1.,0.,0.,0.],
                    [0.,wf,-wf,0.],[0.,0.,we*we,0.]])
        B=np.array([0.,1.,0.,0.])
        if max(np.linalg.eigvals(A).real)>=0:raise ArithmeticError("The grid energy loop is unstable.")
        return A,B

    def gains(self,freq):
        A,B=self.matrices()
        return np.array([np.linalg.solve(2j*np.pi*f*np.eye(4)-A,B)[0] for f in freq])

    def record(self,t,port_power):
        A,B=self.matrices()
        # First-order hold exactly reproduces a piecewise-linear withdrawal.
        M=np.zeros((6,6));M[:4,:4]=A;M[:4,4]=B;M[4,5]=1.
        dt=np.diff(t)
        if np.ptp(dt)>1.e-10:raise ValueError("A uniform sampled power record is required.")
        period=float(dt[0])
        transition=expm(period*M)
        state=np.zeros(4);out=np.zeros((len(t),4))
        for i in range(len(t)-1):
            slope=(port_power[i+1]-port_power[i])/period
            state=transition[:4,:4]@state+transition[:4,4]*port_power[i]+transition[:4,5]*slope
            out[i+1]=state
        return out

class FastControlDesign:
    def __init__(self,model,t,measured,freq):
        self.model=model;self.freq=np.asarray(freq)
        angular=np.exp(2j*np.pi*t[:,None]*self.freq)
        design=np.c_[angular.real,-angular.imag]*np.sqrt(2.)
        params,_,_,_=np.linalg.lstsq(design,measured,rcond=None)
        k=len(freq)
        self.z=params[:k]+1j*params[k:]
        if abs(np.sqrt(2.)*(angular@self.z).real-measured).max()>2.e-8:
            raise ArithmeticError("The measured excitation uses a different frequency basis.")
        self.grid=FrontEnergyLoop(FeederInterface()).gains(freq)
        self.obs=[]
        for f,g in zip(freq,self.grid):
            H=model.fr(f)*1000.
            # Capacitor energy derivative adds to the power from actual load and storage currents.
            # Linear DC input P = sum[(il-ib)dv + V(dil-dib) + j*w*C*V*dv].
            from electrical import C,TAUL,TAUS
            l=1./(1+2j*np.pi*f*TAUL);b=1./(1+2j*np.pi*f*TAUS)
            offset=(model.p-model.s-model.p*l+model.s*b)/VDC/1000.+2j*np.pi*f*C*VDC/1000.
            pac=g*(np.r_[l,-b]+offset@H)
            w=loss_factor(model,f,R_WIND,orders=63)*1000.
            self.obs.append((H,pac,w))
        reference=self.components(self.z,np.zeros_like(self.z))
        self.scale=np.maximum(reference,1.e-14)
        # Same weights apply to all ablations. Charging power receives its own normalization.
        self.weight=np.array([.30,.40,.30])
        self.available=np.maximum(0.,100.-abs(model.s/1000.))

    def components(self,z,u):
        result=np.zeros(3)
        for p,b,(h,ac,w) in zip(z,u,self.obs):
            vec=np.r_[p,b]
            result+=[sum(abs(h@vec)**2),abs(ac@vec)**2,sum(abs(w@vec)**2)]
        return result

    def unpack(self,x,timing,storage):
        shift=x[:2] if timing else np.zeros(2)
        z=self.z*np.exp(-2j*np.pi*self.freq[:,None]*np.r_[0.,shift][None,:])
        if storage:
            k=self.z.size
            vals=x[(2 if timing else 0):]
            b=(vals[:k]+1j*vals[k:]).reshape(self.z.shape)
        else:b=np.zeros_like(z)
        return z,b

    def value(self,x,timing,storage):
        z,b=self.unpack(x,timing,storage)
        score=self.weight@(self.components(z,b)/self.scale)
        return score+.02*np.sum(abs(b)**2)/np.sum(abs(self.z)**2)

    def limits(self,x,timing,storage):
        z,b=self.unpack(x,timing,storage)
        envelope=np.sqrt(2.)*abs(b)
        return np.r_[(self.available-envelope.sum(axis=0))/100.,
                     (400.-(2*np.pi*self.freq[:,None]*envelope).sum(0))/400.]

    def stationary_storage(self,shift):
        z=self.z*np.exp(-2j*np.pi*self.freq[:,None]*np.r_[0.,shift][None,:])
        result=[]
        for p,group in zip(z,self.obs):
            gram=np.zeros((6,6),complex)
            for coeff,op in zip(self.weight/self.scale,group):
                u=np.atleast_2d(op)
                gram+=coeff*u.conj().T@u
            penalty=.02/np.sum(abs(self.z)**2)
            normal=gram[3:,3:]+penalty*np.eye(3)
            result.append(np.linalg.solve(normal,-gram[3:,:3]@p))
        return np.asarray(result)

    def variable_projection(self,timing):
        def complete(shift):
            b=self.stationary_storage(shift)
            return np.r_[shift if timing else [],b.real.ravel(),b.imag.ravel()]
        def score(shift):
            x=complete(shift)
            if self.limits(x,timing,True).min()<-1.e-7 or abs(x[-2*self.z.size:]).max()>5.:
                return 1.e8
            return self.value(x,timing,True)
        initial=np.zeros(2)
        if timing:
            seeds=np.linspace(-.08,.08,13)
            v=[(score(np.array([u,w])),u,w) for u in seeds for w in seeds]
            _,u,w=min(v);initial=np.array([u,w])
            polish=minimize(score,initial,method="Nelder-Mead",bounds=[(-.08,.08)]*2,
                            options={"xatol":1.e-10,"fatol":1.e-12})
            if polish.fun<score(initial):initial=polish.x
        return complete(initial) if score(initial)<1.e7 else None

    def policy(self,label,seeds):
        timing=label in ("Timing","Joint");storage=label in ("Storage","Joint")
        N=(2 if timing else 0)+(2*self.z.size if storage else 0)
        if not N:return self.z,np.zeros_like(self.z),0.,0.,1.,np.zeros(0)
        limits=([(-.08,.08)]*2 if timing else [])+([(-5.,5.)]*(2*self.z.size) if storage else [])
        if storage:
            conditioned=self.variable_projection(timing)
            if conditioned is not None:seeds=[*seeds,conditioned]
        candidates=[(self.value(x,timing,storage),x.copy()) for x in seeds]
        for start in seeds:
            result=minimize(self.value,start,args=(timing,storage),bounds=limits,
                            constraints=([{"type":"ineq","fun":self.limits,"args":(timing,storage)}] if storage else []),
                            method="SLSQP",options={"ftol":2.e-10,"maxiter":140})
            if result.success and (not storage or self.limits(result.x,timing,storage).min()>-2.e-8):
                candidates.append((result.fun,result.x))
        val,sol=min(candidates,key=lambda pair:pair[0])
        z,b=self.unpack(sol,timing,storage)
        return z,b,*(sol[:2] if timing else (0.,0.)),val,sol

@njit(cache=True)
def replay_windings(angles,buses):
    n=len(buses)
    out=np.zeros((n,4));v=np.full(4,800.)
    corners=np.zeros(6);loc=np.zeros(4);pos=np.zeros(4);curr=np.zeros((6,4))
    sign=np.zeros((5,4));comm=np.zeros(4)
    for i in range(n):
        v[1:]=buses[i]
        magnetic_cycle(angles[i],v,corners,loc,pos,curr,sign,out[i],comm)
    return out

def physical(model,t,freq,source,compensator):
    omega=2*np.pi*freq
    control=np.c_[source,compensator]
    def inp(u):
        return np.sqrt(2.)*(np.exp(1j*omega*u)@control).real*1000.
    sim=solve_ivp(lambda u,x:model.rhs(u,x,inp),(t[0],t[-1]),model.x,method="DOP853",t_eval=t,
                  rtol=2.e-8,atol=2.e-9,max_step=.009)
    if not sim.success:raise ArithmeticError(sim.message)
    states=sim.y.T
    angle=model.phi+KP*(VDC-states[:,:3])+KI*states[:,3:6]
    phase=np.c_[np.zeros(len(t)),np.clip(angle,-.85,.85)]
    volts=np.c_[np.full(len(t),VDC),states[:,:3]]
    from electrical import B,FS
    diff=phase[:,1:]-phase[:,0,None]
    feed=CELLS*(-B[0,1:]*VDC*volts[:,1:]*diff*(1.-abs(diff)/np.pi)).sum(1)/(2*np.pi*FS)/1000.
    rms=replay_windings(phase,volts[:,1:])
    copper=CELLS*(rms**2@R_WIND)/1000.
    ac=FrontEnergyLoop(FeederInterface()).record(t,feed-feed[0]+copper-copper[0])
    z=np.sqrt(2.)*(np.exp(1j*t[:,None]*omega)@control).real
    decay=[]
    for b in np.array_split(np.arange(len(t)),24):
        obj=BusModel(model.p+1000.*z[b,:3].mean(0),model.s+1000.*z[b,3:].mean(0))
        decay.append(obj.alpha)
    return dict(voltage=states[:,:3],winding=rms,pcc=ac[:,0],stored_kJ=-ac[:,1],
                dc=feed-feed[0],load=z[:,:3],battery=z[:,3:],decay=np.array(decay))

def study_control():
    d=np.load(OUT/"day_M4.npz")
    old=np.load(OUT/"joint_timing_replay.npz")
    fi=pd.read_csv(OUT/"spectral_local_recourse.csv").query("slot==168").frequency_Hz.to_numpy()
    t=old["time"];m=BusModel(d["load"][168]*1000.,d["battery"][168]*1000.)
    design=FastControlDesign(m,t,old["Uncontrolled_load_kW"],fi)
    records={"time":t,"frequencies":fi,"weights":design.weight,"scales":design.scale}
    out=[];history={}
    for label in ("Uncontrolled","Timing","Storage","Joint"):
        n=2*len(fi)*3
        seeds={"Uncontrolled":[np.zeros(0)],"Timing":[np.zeros(2),np.full(2,.04),np.array([-.04,.04])],
               "Storage":[np.zeros(n)],"Joint":[np.r_[history.get("Timing",np.zeros(2)),history.get("Storage",np.zeros(n))],
               np.r_[np.zeros(2),history.get("Storage",np.zeros(n))],np.r_[history.get("Timing",np.zeros(2)),np.zeros(n)]]}[label]
        z,b,sb,sc,score,sol=design.policy(label,seeds);history[label]=sol
        record=physical(m,t,fi,z,b)
        fixed=t>=2.
        out.append((label,score,sb,sc,np.std(record["pcc"][fixed]),np.max(np.ptp(record["voltage"][fixed],axis=0)),
                    np.sqrt(np.mean(np.var(record["winding"][fixed],axis=0))),min(record["decay"]),
                    np.max(abs(record["battery"])),np.max(abs(np.diff(record["battery"],axis=0)/np.diff(t)[:,None]))))
        for key,value in record.items():records[label+"_"+key]=value
        print(label,out[-1][4:8],flush=True)
    np.savez_compressed(OUT/"pcc_joint_ablations.npz",**records)
    pd.DataFrame(out,columns=["control","objective","time_B_s","time_C_s","grid_sd_kW","bus_p2p_V","winding_sd_A","min_decay_s","storage_kW","storage_slew_kW_s"]).to_csv(OUT/"pcc_joint_metrics.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(1):study_control()
