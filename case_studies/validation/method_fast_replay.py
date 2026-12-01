"""Four policy replays with common arrivals, hardware and an identical physical measurement chain.

M1 sees only a scalar externally calibrated grid-active response. M2 uses its
postfault-oriented schedule. M3 and M4 use the same local dynamic-safety controller
on their own macro schedules; M4's distinctive action is preventive.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort,SpectrumFeedback,replay_full
from paired_control_attribution import realized_timing
from inputs import OUT

def aggregate_decision(plant):
    # An equal-perturbation common-mode test identifies just two external complex
    # responses: total training and total BES power. Internal states are not inputs
    # to the aggregate controller. Identical hardware shares the fast BES reference.
    f=plant.freq;idx=np.unique(np.r_[1,np.geomspace(1,len(f)-1,200).astype(int),len(f)-1])
    samples=np.array([plant.plant.response(f[k])[2] for k in idx])
    grid=np.c_[samples[:,:3].mean(1),samples[:,3:].mean(1)]
    ext=np.zeros((len(f),2),complex)
    for i in range(2):
        ext[1:,i]=np.interp(np.log(f[1:]),np.log(f[idx]),grid[:,i].real)+1j*np.interp(np.log(f[1:]),np.log(f[idx]),grid[:,i].imag)
    ext[-1]=ext[-1].real
    G=np.repeat(ext,3,axis=1)
    plant.gram=G.conj()[:,:,None]*G[:,None,:]/4.
    penalty=.030**2+(2*np.sin(np.pi*f*plant.src.dt)/(plant.src.dt*175.))**2
    reg=plant.gram[:,3:,3:]+np.eye(3)*penalty[:,None,None]
    plant.gain=-np.linalg.solve(reg,plant.gram[:,3:,:3])
    plant.marginal=plant.gram[:,:3,:3]+plant.gram[:,:3,3:]@plant.gain

def run(methods=("M1","M2","M3","M4"),stem="method_fast_window",actions="method_fast_actions"):
    rows=[];packed={};ledger=[]
    for m in methods:
        src=MeasuredCohort(m,168);fb=SpectrumFeedback(src)
        if m=="M1":aggregate_decision(fb)
        for frac in (.25,.5,1.):
            fb.hardware.slew=400.*frac
            if m=="M2":
                wave=src.base;shifts=np.zeros(len(src.jobs),int);on=False
            else:
                _,w0,_=fb.optimize_timing(False);_,w1,_=fb.optimize_timing(True)
                wave,shifts,_,_=realized_timing(fb,[w0,w1]);on=True
            result,record=replay_full(src,fb,m,wave,on)
            energy=np.max(abs((wave-src.base).sum(axis=0)*src.dt/3600.))
            if energy>1e-8:raise ArithmeticError("Microscopic control altered the executed work")
            rows.append(dict(method=m,ramp_fraction=frac,slot=168,gangs=len(shifts),shifted_gangs=np.count_nonzero(shifts),
                             work_energy_difference_kWh=energy,storage_throughput_kWh=abs(record["battery"]).sum()*src.dt/3600.,**result))
            for j,(job,shift) in enumerate(zip(src.jobs,shifts)):
                ledger.append((m,frac,job.job,job.port+1,job.servers,shift))
            for key in ("load","battery","pcc","voltage","winding","decay"):
                packed[f"{int(100*frac)}_{m}_{key}"]=record[key]
            packed[f"{m}_mean"]=src.mean
            print(m,frac,result["pcc_sd_kW"],flush=True)
    packed["time"]=(np.arange(src.n)+1)*src.dt
    pd.DataFrame(rows).to_csv(OUT/(stem+".csv"),index=False)
    pd.DataFrame(ledger,columns="method ramp_fraction job port servers shift_samples".split()).to_csv(OUT/(actions+".csv"),index=False)
    np.savez_compressed(OUT/(stem+".npz"),**packed)
if __name__=="__main__":
    with threadpool_limits(1):run()
