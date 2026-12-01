"""Matched voltage and fast-control counterfactuals for R16d and R17.

The original measured window and its nominal controllers are retained bit for bit.
The barrier-coherent stress replay is constructed, not a second field measurement.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.signal import welch
from broadband_task_control import MeasuredCohort, SpectrumFeedback, replay_full
from network import background, sweep
from inputs import OUT

MODES=("Uncontrolled","Timing","Storage","Joint")
BANDS=((.25,1.5),(1.5,4.5),(4.5,10.))
FRACTIONS=(.25,.50,1.0)

def feeder(methods=("M1","M2","M3","M4"),filename="paired_voltage_attribution.csv"):
    rows=[]
    bg=background()
    cases=(("Recorded",1.,1.04),("Heavy demand",1.12,1.04),("Low source",1.,1.02),
           ("Combined",1.12,1.02))
    for method in methods:
        with np.load(OUT/f"day_{method}.npz") as day:
            power,requested,node=day["pg"],day["q"],int(day["node"])
            for name,k,source in cases:
                q=requested.copy()
                for iteration in range(32):
                    v,amps,it=sweep(bg*k,power,q,node,vsub=source)
                    cap=np.sqrt(np.maximum((1250.*v[:,node-1])**2-power**2,0.))
                    update=np.clip(requested,-cap,cap)
                    if np.max(abs(update-q))<1.e-7:break
                    q=update
                else:raise ArithmeticError("AC converter current limiting did not converge")
                unsupported,_,_=sweep(bg*k,power,np.zeros_like(q),node,vsub=source)
                if np.max(np.hypot(power,q)-1250*v[:,node-1])>1e-5:
                    raise ArithmeticError("Unrealizable AC terminal injection")
                if name=="Recorded" and np.max(abs(v-day["v"]))>2.e-5:
                    raise ArithmeticError("Recorded nominal method does not reproduce its feeder trajectory")
                for t,(z,w) in enumerate(zip(v[:,1:],unsupported[:,1:])):
                    rows.append((name,method,t,node,power[t],requested[t],q[t],z.min(),z.max(),
                                 np.max(abs(z-1)),np.max(abs(w-1)),w.min(),int(np.abs(z-1).argmax())+2,
                                 int(z.min()<.95 or z.max()>1.05),amps[t].max(),it))
    cols="case method slot node P_kW Q_request_kvar Q_delivered_kvar minimum_pu maximum_pu maximum_abs_dev_pu Q0_max_abs_dev_pu Q0_minimum_pu binding_node voltage_violation peak_line_A AC_iterations".split()
    data=pd.DataFrame(rows,columns=cols)
    data.to_csv(OUT/filename,index=False)
    print(data.groupby(["case","method"]).agg(minimum=("minimum_pu","min"),violation_slots=("voltage_violation","sum")).to_string(),flush=True)

def coherent(cohort):
    # A common timing reference is the earliest listed gang (tie: numerical job ID).
    # Only the communication clock is hypothesized, using an existing 300 s waveform.
    # Each original port mean, group size and group RMS are kept.
    anchor=min((j for j in cohort.jobs if np.std(j.samples)>1.e-10),key=lambda j:j.job)
    unit=(anchor.samples-anchor.samples.mean())/anchor.samples.std()
    cohort.jobs=[replace(j,samples=unit*np.std(j.samples)) for j in cohort.jobs]
    cohort.base=cohort.clocked(np.zeros(len(cohort.jobs),dtype=int))
    cohort.gang_spectra=np.array([np.fft.rfft(j.samples)/cohort.n for j in cohort.jobs])
    cohort.base_spectrum=np.fft.rfft(cohort.base,axis=0)/cohort.n
    return anchor.job

def fast_scale(hardware,command):
    base=hardware.base
    if np.min(hardware.guards(np.zeros_like(command)))<-1.e-8:
        raise ArithmeticError("Infeasible scheduled battery operating point")
    pos=np.maximum(command.max(0),1.e-15)
    neg=np.maximum(-command.min(0),1.e-15)
    peak=np.max(abs(command-np.roll(command,1,axis=0)))/hardware.dt
    alpha=float(np.clip(min(1.,np.min((hardware.power-base)/pos),np.min((hardware.power+base)/neg),
                            hardware.slew/max(peak,1.e-15)),0.,1.))
    energy=hardware.energy(alpha*command)
    if energy.min()<hardware.low or energy.max()>hardware.high:
        _,alpha=hardware.admissible(command)
    return alpha

def realized_timing(feedback,warm):
    """Common storage feedback; coordinate search scores the actually admissible command."""
    src=feedback.src
    options=np.exp(-2j*np.pi*src.freq[:,None]*src.dt*np.arange(5)[None,:])
    m0=feedback.gram[:,:3,:3];m1=feedback.marginal;weight=feedback.weights
    def score(z):
        uncon=np.einsum("fij,fj->fi",feedback.gain,z)
        uncon[0]=0.;uncon[-1]=uncon[-1].real
        ref=np.fft.irfft(src.n*uncon,n=src.n,axis=0)
        scale=fast_scale(feedback.hardware,ref)
        def quadratic(matrix):
            return np.sum(weight*np.einsum("fi,fij,fj->f",z.conj(),matrix,z).real)
        baseline=quadratic(m0)
        return baseline+scale*(2.-scale)*(quadratic(m1)-baseline)
    starts=[np.zeros(len(src.jobs),dtype=int),*warm]
    ranked=[]
    for shift in starts:
        z=np.fft.rfft(src.clocked(shift),axis=0)/src.n
        ranked.append((score(z),shift.copy(),z))
    current,shift,z=min(ranked,key=lambda row:row[0]);initial=current
    order=np.argsort([-np.mean(j.samples**2) for j in src.jobs],kind="stable")
    for epoch in range(1,31):
        changed=False
        for j in order:
            port=src.ports[j];column=z[:,port]-src.gang_spectra[j]*options[:,shift[j]]
            best=shift[j];cost=current
            for k in range(5):
                if k==shift[j]:continue
                z[:,port]=column+src.gang_spectra[j]*options[:,k]
                candidate=score(z)
                if candidate<cost-1e-12*max(1.,abs(cost)):best,cost=k,candidate
            z[:,port]=column+src.gang_spectra[j]*options[:,best]
            changed|=best!=shift[j];shift[j]=best;current=cost
        if not changed:break
    if abs(score(z)-current)>1e-7 or current>initial+1e-8:raise ArithmeticError("Physical cost mismatch")
    return src.clocked(shift),shift,current,epoch

def fast():
    metrics=[];ledger=[];record={}
    old=np.load(OUT/"broadband_mission_control.npz");stats=pd.read_csv(OUT/"broadband_mission_metrics.csv").set_index("control")
    record["time"]=old["time"]
    for case in ("Recorded","Coherent"):
        src=MeasuredCohort("M4",168);original=np.array([j.samples.std() for j in src.jobs])
        anchor=coherent(src) if case=="Coherent" else -1
        if np.max(abs(original-np.array([j.samples.std() for j in src.jobs])))>1e-9:raise ArithmeticError("Gang RMS changed")
        fb=SpectrumFeedback(src)
        timing,phase,_=fb.optimize_timing(False);_,both,_=fb.optimize_timing(True)
        for k,job in enumerate(src.jobs):
            ledger.append((case,anchor,k,job.job,job.port+1,job.servers,original[k],job.samples.std(),job.samples.mean()))
        cached={}
        for fraction in FRACTIONS:
            fb.hardware.slew=400.*fraction
            wave,shift,score,epochs=realized_timing(fb,[phase,both])
            controls=[(src.base,np.zeros(len(src.jobs),int),False),(timing,phase,False),
                      (src.base,np.zeros(len(src.jobs),int),True),(wave,shift,True)]
            for mode,(work,acts,bes) in zip(MODES,controls):
                if mode in cached and not bes:
                    summary,sig=cached[mode];summary=summary.copy()
                    summary["slew_guard_kW_s"]=fb.hardware.slew
                else:
                    summary,sig=replay_full(src,fb,mode,work,bes)
                    if not bes:cached[mode]=summary.copy(),sig
                delta=sig["load"]-sig["battery"]
                win=old["time"]>=2.
                throughput=np.sum(abs(sig["battery"]))*src.dt/3600.
                thermal=np.sqrt(np.mean(np.var(sig["winding"][win],axis=0)))
                def harmonic_power(y):
                    freq,ps=welch(y[win],fs=1/src.dt,nperseg=2048,noverlap=1536,axis=0)
                    return [(ps[(freq>=lo)&(freq<hi)].sum(axis=0)*(freq[1]-freq[0])).sum() for lo,hi in BANDS]
                check=harmonic_power(sig["pcc"])
                if not np.allclose(check,[summary[k] for k in ("band_low_kW2","band_mid_kW2","band_high_kW2")],rtol=1e-8):
                    raise ArithmeticError("Independent PSD integral failed")
                if case=="Recorded" and fraction==1. and mode!="Joint" and not np.allclose(sig["pcc"],old[mode+"_pcc"],atol=1e-7):
                    raise ArithmeticError("Nominal recorded window differs from published controls")
                if abs(work.mean(0)).max()>1e-8 or summary["minimum_decay_s"]<=0:raise ArithmeticError("Energy or stability check failed")
                metrics.append(dict(case=case,ramp_fraction=fraction,slew_limit_kW_s=fb.hardware.slew,**summary,
                                    fast_throughput_kWh=throughput,net_port_rms_kW=np.sqrt(np.mean(delta[win]**2)),
                                    work_rms_kW=np.sqrt(np.mean(work[win]**2)),replay_winding_sd_A=thermal,
                                    shifted_gangs=int(np.count_nonzero(acts)),gangs=len(acts),
                                    joint_coordinate_passes=epochs if mode=="Joint" else 0))
                prefix=f"{case}_{int(100*fraction)}_{mode}_"
                # Panel arrays are actual commands, work and AC powers; all summary integrals remain auditable.
                for name in ("load","battery","pcc"):record[prefix+name]=sig[name]
                record[prefix+"shifts"]=acts
            print(case,fraction,"completed",flush=True)
    out=pd.DataFrame(metrics);out.to_csv(OUT/"paired_broadband_attribution.csv",index=False)
    pd.DataFrame(ledger,columns="case anchor_job gang job port servers original_rms_kW replay_rms_kW mean_delta_kW".split()).to_csv(OUT/"paired_broadband_gangs.csv",index=False)
    np.savez_compressed(OUT/"paired_broadband_attribution.npz",**record)
    print(out[["case","ramp_fraction","control","pcc_sd_kW","band_low_kW2","band_high_kW2","fast_throughput_kWh"]].to_string(index=False),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("voltage","fast"));args=parser.parse_args()
    with threadpool_limits(1):
        if args.stage=="voltage":feeder()
        else:fast()
