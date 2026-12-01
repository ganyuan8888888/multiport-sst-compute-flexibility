"""Frequency-resolved constrained storage and matched schedule/controller comparisons.

The aggregate controller identifies common-mode PCC channels only. The multiport
controller also observes bridge currents and bus voltages. Both use the same bank
ratings, time-domain constraints and the same group-timing candidates. All published
metrics are remeasured by the original independent nonlinear chronological replay.
"""
import argparse
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize,LinearConstraint
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort,SpectrumFeedback,replay_full
from electrical import VDC,FS,CELLS,R_WIND,KP,KI,terminal,exact_cycle
from method_fast_replay import aggregate_decision
from paired_control_attribution import realized_timing
from inputs import OUT

def discrete_transfer(a,b,c,z):
    eigen,vec=np.linalg.eig(a)
    rhs=np.linalg.solve(vec,b)
    return np.einsum("oj,fj,ji->foi",c@vec,1./(z[:,None]-eigen[None,:]),rhs,optimize=True)

def endpoint(plant,state):
    volts=np.r_[VDC,state[:3]]
    phi=np.r_[0.,np.clip(plant.phi+KP*(VDC-state[:3])+KI*state[3:6],-.85,.85)]
    q,rms=exact_cycle(phi/(2*np.pi),volts)
    grid=CELLS*(q[0]+rms**2@R_WIND)/1000.
    return np.r_[grid,state[:3],rms]

class SampledOutput:
    def __init__(self,feedback):
        self.src=feedback.src
        m=feedback.m
        z=np.exp(2j*np.pi*self.src.freq*self.src.dt)
        # Central differences of the SAME watt and winding-current observables as
        # the nonlinear replay. In particular the grid channel contains copper loss.
        jac=[]
        for k,x in enumerate(m.x):
            dx=1.e-5*max(abs(x),1.)
            step=np.zeros(12);step[k]=dx
            jac.append((endpoint(m,m.x+step)-endpoint(m,m.x-step))/(2*dx))
        c=np.array(jac).T
        self.channel=discrete_transfer(feedback.plant.ad,feedback.plant.bd,c,z)*z[:,None,None]
        a,b=feedback.plant.front.matrices()
        mat=np.zeros((6,6));mat[:4,:4]=a;mat[:4,4]=b;mat[4,5]=1.
        f=expm(self.src.dt*mat)
        prev=f[:4,4]-f[:4,5]/self.src.dt;after=f[:4,5]/self.src.dt
        e=np.array([[1.,0.,0.,0.]])
        h=discrete_transfer(f[:4,:4],np.column_stack((prev,after)),e,z)[:,0]
        self.channel[:,0]*=(h[:,0]+z*h[:,1])[:,None]
        self.channel[0]=0.;self.channel[-1]=self.channel[-1].real
        if not np.isfinite(self.channel).all():raise ArithmeticError("Unstable held-frequency solve")
        # Verify the modal decomposition independently of the eigensolver formula.
        for ix in np.unique(np.linspace(1,len(z)-2,12).astype(int)):
            ref=z[ix]*c[1:]@np.linalg.solve(z[ix]*np.eye(12)-feedback.plant.ad,feedback.plant.bd)
            if np.max(abs(ref-self.channel[ix,1:]))>1e-7:raise ArithmeticError("Held-output transfer disagreement")

def actuator_basis(plant,wave,aggregate):
    h=plant.channel;src=plant.src
    z=np.fft.rfft(wave,axis=0)/src.n
    grid=h[:,0,:]
    gv=grid[:,:3];gu=grid[:,3:]
    if aggregate:
        gv=np.repeat(gv.mean(1)[:,None],3,1);gu=np.repeat(gu.mean(1)[:,None],3,1)
    denom=np.maximum((abs(gu)**2).sum(1),1e-16)
    common=-(gu.conj()/denom[:,None])*np.einsum("fp,fp->f",gv,z)[:,None]
    native=[common]
    if not aggregate:
        # At each frequency solve the constrained internal-voltage/current least
        # squares problem in the null space of the PCC row.
        internal=h[:,1:].copy()
        internal[:,:3]/=.1;internal[:,3:]/=2.
        direct=np.einsum("fij,fj->fi",internal[:,:,:3],z)
        acc=internal[:,:,3:]; adj=acc.conj().transpose(0,2,1)
        reg=np.eye(3)[None]*.0009
        matrix=adj@acc+reg
        u=-np.linalg.solve(matrix,np.einsum("fij,fj->fi",adj,direct))
        vec=np.linalg.solve(matrix,gu.conj())
        norm=np.einsum("fp,fp->f",gu,vec).real
        residual=np.einsum("fp,fp->f",gu,u)+np.einsum("fp,fp->f",gv,z)
        balanced=u-vec*(residual/np.maximum(norm,1e-14))[:,None]
        native.extend([balanced,u])
    f=src.freq
    slow=1/(1+(f/1.5)**4);mid=(1-slow)/(1+(f/4.5)**4)
    bands=[slow,mid,1.-slow-mid]
    # The aggregate controller can allocate its common reference asymmetrically
    # using known storage headroom even though it cannot see internal transfer gains.
    k=len(native)*len(bands)*3
    fft=np.zeros((len(f),3,k),complex);j=0
    for cmd in native:
        cmd[0]=0.;cmd[-1]=cmd[-1].real
        for band in bands:
            for p in range(3):
                fft[:,p,j]=band*cmd[:,p];j+=1
    return z,fft

def solve_coefficients(src,hardware,h,z,basis,aggregate,grid_scale=.02):
    K=basis.shape[-1];n=src.n
    u=np.fft.irfft(n*basis,n=n,axis=0)
    slopes=(u-np.roll(u,1,axis=0))/src.dt
    up=hardware.power-hardware.base;dn=hardware.power+hardware.base
    # Treat every sample, every port and the wrap exactly. Add violated time rows
    # until the full dense matrix satisfies all engineering limits.
    flat=u.reshape(-1,K);gradient=slopes.reshape(-1,K);count=len(flat)
    matrices=(flat,flat,gradient,gradient);signs=(1.,-1.,1.,-1.)
    def active_rows(indices):
        return np.array([signs[i//count]*matrices[i//count][i%count] for i in indices])
    def demand_rows(x):
        power=flat@x;slope=gradient@x
        return np.concatenate((power,-power,slope,-slope))
    hi=np.r_[np.tile(up,n),np.tile(dn,n),np.full(6*n,hardware.slew)]
    if aggregate:
        h=h[:,:1,:].copy()
        for a in (0,3):h[:,:,a:a+3]=h[:,:,a:a+3].mean(2,keepdims=True)
        weights=np.ones(1)
    else:
        # A 20 W grid deviation, a 0.10 V bus deviation or a 2 A coil
        # deviation each contributes one unit. Report sensitivity separately.
        weights=np.r_[1.,np.full(3,grid_scale/.1),np.full(4,grid_scale/2.)]
    h=h*weights[None,:,None]
    raw=np.einsum("fop,fp->fo",h[:,:,:3],z)
    ps=np.r_[1.,np.full(len(z)-2,np.sqrt(2.)),1.]
    raw=raw*ps[:,None]
    gram=np.eye(K)*1.e-10;lin=np.zeros(K)
    def blocks():
        for start in range(0,len(z),256):
            ix=slice(start,min(len(z),start+256))
            resp=np.einsum("fop,fpk->fok",h[ix,:,3:],basis[ix])
            resp*=ps[ix,None,None]
            yield raw[ix].reshape(-1),resp.reshape(-1,K)
    for val,op in blocks():
        gram+=(op.conj().T@op).real;lin+=(op.conj().T@val).real
    scale=max(1.,np.max(abs(gram)))
    active=set();coef=np.zeros(K);rounds=0
    for rounds in range(60):
        ids=np.array(sorted(active),int)
        constraints=[LinearConstraint(active_rows(ids),-np.inf,hi[ids])] if len(ids) else []
        result=minimize(lambda x:(.5*x@gram@x+lin@x)/scale,coef,jac=lambda x:(gram@x+lin)/scale,
                        constraints=constraints,bounds=[(-5.,5.)]*K,method="SLSQP",
                        options={"ftol":2.e-13,"maxiter":500})
        if not result.success:raise ArithmeticError("Time-domain coefficient solve: "+result.message)
        coef=result.x;violation=demand_rows(coef)-hi
        if np.max(violation)<2e-6:break
        indices=np.argpartition(violation,-24)[-24:]
        prev=len(active);active.update(indices[violation[indices]>1.e-7].tolist())
        if len(active)==prev:raise ArithmeticError("Active times stalled")
    else:raise ArithmeticError("Actuator separation budget")
    cmd=np.einsum("tpk,k->tp",u,coef)
    cmd,rad=hardware.admissible(cmd)
    if rad<.9999:raise ArithmeticError("Unaccounted storage energy limit")
    score=0.
    for val,op in blocks():
        residual=val+op@(coef*rad)
        score+=float(np.vdot(residual,residual).real)
    return cmd,score,rounds+1

def experiment(methods,slots,primary,stem,grid_scale=.02,sensitivity=False,paired_window=False):
    rows=[];actions=[];packed={};old=pd.read_csv(OUT/"coordinated_fast_actions.csv")
    base=pd.read_csv(OUT/"method_fast_actions.csv")
    for m in methods:
        for slot in slots:
            src=MeasuredCohort(m,slot);fb=SpectrumFeedback(src);p=SampledOutput(fb);t=(np.arange(src.n)+1)*src.dt
            for fraction in ((.25,) if paired_window else ((.25,1.) if sensitivity else ((.25,.5,1.) if primary else (.25,)))):
                fb.hardware.slew=400.*fraction
                for mode in (("Aggregate","Multiport") if not primary else (("Aggregate",) if m=="M1" else ("Multiport",))):
                    agg=mode=="Aggregate";tic=perf_counter()
                    prev=old if m=="M4ramp14" else (pd.read_csv(OUT/"certified_fast_actions.csv") if m=="M4cert" else base[base.method==m])
                    guessed=[np.zeros(len(src.jobs),int)]
                    if primary and not paired_window and slot==168:
                        hist=prev[prev.ramp_fraction==fraction]
                        if sorted(hist.job)==sorted(g.job for g in src.jobs):
                            guessed.append(hist.set_index("job").loc[[g.job for g in src.jobs],"shift_samples"].to_numpy(int))
                    # Both controllers get the same class of legal gang offsets. Candidates are
                    # labelled by job ID and include the reference controller's native timing.
                    scores=[];unique=set()
                    if not primary or paired_window:
                        single=SpectrumFeedback(src);aggregate_decision(single)
                        _,clock,_=single.optimize_timing(True);guessed.append(clock);del single
                    elif not agg:
                        _,clock,_=fb.optimize_timing(True);guessed.append(clock)
                    else:
                        single=SpectrumFeedback(src);aggregate_decision(single)
                        _,clock,_=single.optimize_timing(True);guessed.append(clock)
                    for shifts in guessed:
                        token=tuple(shifts)
                        if token in unique:continue
                        unique.add(token)
                        wave=src.clocked(shifts)
                        z,series=actuator_basis(p,wave,agg)
                        cmd,cost,it=solve_coefficients(src,fb.hardware,p.channel,z,series,agg,grid_scale)
                        scores.append((cost,it,shifts,wave,cmd))
                    cost,it,shifts,wave,cmd=min(scores,key=lambda s:s[0])
                    wall=perf_counter()-tic
                    metric,sig=replay_full(src,fb,m,wave,True,command=cmd,substeps=128 if sensitivity or paired_window else 8)
                    delta=abs((wave-src.base).sum(0)*src.dt/3600).max()
                    if delta>1e-8:raise ArithmeticError("Work lost in timing")
                    rows.append(dict(method=m,design=mode,grid_scale_kW=grid_scale,slot=slot,ramp_fraction=fraction,gangs=len(shifts),
                        shifted_gangs=np.count_nonzero(shifts),work_energy_difference_kWh=delta,storage_throughput_kWh=abs(cmd).sum()*src.dt/3600.,
                        predicted_score=cost,active_set_iterations=it,offline_design_s=wall,**metric))
                    print(m,slot,mode,fraction,metric["pcc_sd_kW"],metric["bus_sd_V"],metric["winding_sd_A"],flush=True)
                    for job,dt in zip(src.jobs,shifts):actions.append((m,slot,mode,fraction,job.job,job.port+1,int(dt)))
                    if primary and not sensitivity and not paired_window:
                        prefix=f"{int(100*fraction)}_{m}_"
                        for field in ("load","battery","pcc","voltage","winding","decay"):packed[prefix+field]=sig[field]
                        packed["time"]=t
    if sensitivity or paired_window:return pd.DataFrame(rows)
    pd.DataFrame(rows).to_csv(OUT/(stem+".csv"),index=False)
    pd.DataFrame(actions,columns="method slot design ramp_fraction job port shift_samples".split()).to_csv(OUT/(stem+"_actions.csv"),index=False)
    if packed:np.savez_compressed(OUT/(stem+".npz"),**packed)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("method");p.add_argument("--cross",action="store_true");p.add_argument("--weights",action="store_true");p.add_argument("--windows",action="store_true");opt=p.parse_args()
    with threadpool_limits(1):
        if opt.windows:
            if opt.method=="M2":
                rows=[]
                for slot in (96,168,216):
                    src=MeasuredCohort("M2",slot);fb=SpectrumFeedback(src);fb.hardware.slew=100.
                    summary,_=replay_full(src,fb,"M2",src.base,False,substeps=128)
                    rows.append(dict(method="M2",slot=slot,design="Reactive schedule",ramp_fraction=.25,storage_throughput_kWh=0.,**summary))
                samples=pd.DataFrame(rows)
            else:
                samples=experiment([opt.method],(96,168,216),True,"",paired_window=True)
            samples.to_csv(OUT/f"paired_windows_{opt.method}.csv",index=False)
        elif opt.weights:
            tests=[experiment([opt.method],(168,),True,"",grid_scale=value,sensitivity=True) for value in (.005,.02,.08)]
            pd.concat(tests,ignore_index=True).to_csv(OUT/f"weight_response_{opt.method}.csv",index=False)
        else:
            experiment([opt.method],(96,168,216) if opt.cross else (168,),not opt.cross,
                       ("cross_fast_" if opt.cross else "optimized_fast_")+opt.method)
