"""Physical working-point modal spectra and independent time-domain pole identification.

The nonlinear current equation is solved separately for every one-second mean of the
20-ms held-out training records. No independent per-curve scaling or random dispersion.
"""
from dataclasses import dataclass
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.linalg import svd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from electrical import B,C,CELLS,FS,KI,KP,TAUL,TAUS,VDC,BusModel
from sampled_ports import state_matrices
from mission_waves import MissionWaves
from bus_integrator import advance_record
from inputs import OUT

class MultiportSpectrum:
    def __init__(self):
        self.factor=-CELLS*B/(2.*np.pi*FS)
        np.fill_diagonal(self.factor,0.)
        self.diag=np.arange(3)
    def currents(self,angle):
        n=len(angle)
        phases=np.zeros((n,4))
        phases[:,1:]=angle
        delta=phases[:,:,None]-phases[:,None,:]
        odd=delta*(1.-np.abs(delta)/np.pi)
        slope=1.-2*np.abs(delta)/np.pi
        j=self.factor[None,:,:]*VDC*slope
        dphi=-j[:,1:,1:].copy()
        dphi[:,self.diag,self.diag]+=j[:,1:,:].sum(2)
        currents=(self.factor[None,:,:]*odd).sum(2)*VDC
        dvolts=self.factor[None,1:,1:]*odd[:,1:,1:]
        return currents[:,1:],dphi,dvolts
    def operating_angles(self,net,seed):
        phase=np.broadcast_to(seed,net.shape).copy()
        for step in range(16):
            current,dphi,dv=self.currents(phase)
            residual=current-net/VDC
            bad=np.abs(residual).max(1)>2.e-10
            if not bad.any():break
            phase[bad]-=np.linalg.solve(dphi[bad],residual[bad,:,None])[:,:,0]
        current,dphi,dv=self.currents(phase)
        if np.max(abs(current*VDC-net))>3e-6 or np.max(abs(phase))>.85:
            raise ArithmeticError("Sample outside the solved physical phase branch")
        return phase,dphi,dv
    def matrix(self,load,bat,seed):
        p,j,g=self.operating_angles(load-bat,seed)
        a=np.zeros((len(p),12,12))
        a[:,:3,:3]=(g-j*KP[None,None,:])/C[None,:,None]
        a[:,:3,3:6]=j*KI[None,None,:]/C[None,:,None]
        i=self.diag
        a[:,i,i+6]=-1/C;a[:,i,i+9]=1/C
        a[:,i+3,i]=-1
        a[:,i+6,i]=-load/VDC**2/TAUL
        a[:,i+6,i+6]=-1/TAUL
        a[:,i+9,i]=-bat/VDC**2/TAUS
        a[:,i+9,i+9]=-1/TAUS
        return a,p
    def values(self,load,bat,phase):
        matrix,work=self.matrix(load,bat,phase)
        eig=np.linalg.eigvals(matrix);osc=eig.imag>1e-5
        if not np.all(osc.sum(1)==3):
            raise ArithmeticError("Three oscillatory pairs required for this mission")
        modes=eig[osc].reshape(-1,3)
        ids=np.argsort(modes.imag,axis=1);modes=np.take_along_axis(modes,ids,axis=1)
        return -eig.real.max(1),modes,matrix,work

def daily_spectra(method="M4",filename="daily_mode_distribution.npz"):
    src=MissionWaves(method);solver=MultiportSpectrum()
    powers=[];modes=[];margin=[];stations=[];means=[]
    worst_res=0.;max_model_diff=0.
    for t in range(288):
        raw,_=src.slot(t);load=raw.reshape(300,50,3).mean(axis=1)
        battery=np.broadcast_to(1000*src.day["battery"][t],load.shape)
        decay,branches,a,angles=solver.values(load,battery,src.day["phase"][t,1:])
        physical,_=state_matrices(load[0],battery[0],angles[0],np.full(3,VDC))
        max_model_diff=max(max_model_diff,np.max(abs(physical-a[0])))
        independent=BusModel(load[-1],battery[-1])
        ref=np.linalg.eigvals(independent.A);error=np.max(np.min(abs(ref[:,None]-np.linalg.eigvals(a[-1])[None,:]),axis=1))
        worst_res=max(worst_res,error)
        powers.append(load/1000.);modes.append(branches);margin.append(decay)
        _,station,_,_=solver.values(load.mean(0,keepdims=True),battery[:1],src.day["phase"][t,1:])
        stations.append(station[0])
        means.append(load.mean(0)/1000.)
    modes=np.asarray(modes)
    # The separated frequency bands also guarantee a unique chronological branch ordering throughout this case.
    floor_gap=np.diff(modes.imag,axis=-1).min()/(2*np.pi)
    if floor_gap<.5 or worst_res>1e-4 or max_model_diff>2e-8:
        raise ArithmeticError("Independent eigenvalue/branch check failed")
    np.savez_compressed(OUT/filename,clock=(np.arange(288)+.5)/12.,decay=margin,eigen=modes,
                        load_kW=powers,slot_poles=stations,slot_load_kW=means,min_gap_Hz=floor_gap,
                        maximum_fd_pole_error=worst_res,maximum_matrix_difference=max_model_diff)

@dataclass(frozen=True)
class FreeResponse:
    dt: float=.002
    length: int=120
    substeps: int=8
    amplitude: float=.4
    def record(self,model):
        # Six central experiments. Three initial capacitor perturbations and three storage-current
        # perturbations span all observed oscillatory and real channels in the case.
        start=model.x
        y=np.empty((self.length+1,9,6))
        probes=np.zeros((6,12))
        probes[:3,:3]=np.eye(3)*self.amplitude
        probes[3:,9:12]=np.eye(3)*self.amplitude
        loads=np.repeat(model.p[None,:],self.length,axis=0)
        readout=[0,1,2,6,7,8,9,10,11]
        for j,delta in enumerate(probes):
            p,_,_=advance_record(start+delta,loads,model.s,model.phi,self.dt,self.substeps)
            n,_,_=advance_record(start-delta,loads,model.s,model.phi,self.dt,self.substeps)
            out=np.vstack((2*delta,(p-n)))/(2*self.amplitude)
            y[:,:,j]=out[:,readout]
        return y

@dataclass
class Realization:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    spectrum: np.ndarray
    rank: int
    gap: float
    @classmethod
    def fit(cls,markov,rows=16,cols=18):
        # Ho–Kalman / ERA. H0 and H1 differ by exactly one physical sampling interval.
        def hankel(offset):
            blocks=markov[np.add.outer(np.arange(rows),np.arange(cols))+offset]
            return blocks.transpose(0,2,1,3).reshape(rows*markov.shape[1],cols*markov.shape[2])
        h0=hankel(0);h1=hankel(1)
        u,s,vt=svd(h0,full_matrices=False,lapack_driver="gesdd",check_finite=False)
        rank=min(12,int(np.sum(s>s[0]*1.e-8)))
        if rank<6:raise ArithmeticError("Too few observable states for the oscillatory modes")
        u=u[:,:rank];v=vt[:rank,:].T
        root=np.sqrt(s[:rank])
        a=(u.T@h1@v)/root[:,None]/root[None,:]
        c=u[:markov.shape[1]]*root[None,:]
        b=root[:,None]*v[:markov.shape[2]].T
        eig=np.linalg.eigvals(a)
        return cls(a,b,c,eig,rank,float(s[rank-1]/max(s[rank],1e-20)))
    def poles(self,dt):
        poles=np.log(np.asarray(self.spectrum,dtype=complex))/dt
        return poles[(poles.imag>1e-4)&(poles.imag<np.pi/dt-1e-2)]
    def prediction_residual(self,record,start=38):
        # Subsequent signal samples were not part of either fitting Hankel matrix.
        x=self.B.copy()
        fit=[]
        for i in range(len(record)):
            fit.append(self.C@x);x=self.A@x
        reference=record[start:]
        return np.linalg.norm(np.asarray(fit)[start:]-reference)/np.linalg.norm(reference)

def match_poles(ref,estimate):
    if len(estimate)<len(ref):raise ArithmeticError("Missing identified oscillatory pole")
    scale=np.abs(ref)[:,None]
    cost=abs(ref[:,None]-estimate[None,:])/scale
    j,k=linear_sum_assignment(cost)
    if not np.array_equal(j,np.arange(len(ref))):raise ArithmeticError("Pole matching failed")
    return estimate[k]

def identify_slot(item):
    slot,ref,load,battery,config=item
    with threadpool_limits(1):
        base=BusModel(load*1000.,battery*1000.)
        response=config.record(base)
        fit=Realization.fit(response)
        estimates=match_poles(ref,fit.poles(config.dt))
        validation=fit.prediction_residual(response)
        rows=[]
        for i,(expected,realized) in enumerate(zip(ref,estimates)):
            rows.append((slot,i+1,config.dt,config.substeps,config.amplitude,expected.real,expected.imag/(2*np.pi),
                         realized.real,realized.imag/(2*np.pi),fit.rank,fit.gap,validation,abs(realized-expected)/abs(expected)))
        return rows

def independent_poles(method="M4",source="daily_mode_distribution.npz",target="identified_daily_poles.csv"):
    d=np.load(OUT/source)
    day=np.load(OUT/f"day_{method}.npz")
    # All 288 scheduled working points; convergence checked at three predeclared clock times.
    base=[(t,d["slot_poles"][t],d["slot_load_kW"][t],day["battery"][t],FreeResponse()) for t in range(288)]
    for t in (48,168,252):
        for cfg in (FreeResponse(substeps=16),FreeResponse(amplitude=.2)):
            base.append((t,d["slot_poles"][t],d["slot_load_kW"][t],day["battery"][t],cfg))
    rows=[]
    with ProcessPoolExecutor(4) as pool:
        for rec in pool.map(identify_slot,base,chunksize=10):rows.extend(rec)
    labels=["slot","mode","dt","substeps","amplitude","exact_re","exact_Hz","identified_re","identified_Hz",
            "rank","singular_gap","heldout_relative_error","relative_pole_error"]
    pdf=pd.DataFrame(rows,columns=labels)
    if pdf.relative_pole_error.max()>.005 or pdf.heldout_relative_error.max()>.01:
        raise ArithmeticError(f"Independent pole replay error: {pdf.relative_pole_error.max():.4g}, {pdf.heldout_relative_error.max():.4g}")
    pdf.to_csv(OUT/target,index=False)
if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "identify" in sys.argv:independent_poles()
        else:daily_spectra()
