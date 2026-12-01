"""Open- and closed-loop switched predictions on the same declared independent gate clock."""
import numpy as np
import pandas as pd
from scipy.io import loadmat
from bus_integrator import njit
from switching_voltage_reference import derivative
from electrical import KP, KI, FS, CELLS, VDC
from inputs import OUT


@njit(cache=True)
def integrate(init, recorded, use_scope, substeps):
    dt=1.e-7
    state=np.empty(13)
    state[:4]=init[5:9];state[4:7]=VDC
    state[7:10]=init[9:12]/(CELLS*VDC);state[10:13]=init[12:15]/(CELLS*VDC)
    values=np.empty((len(recorded),7));gates=np.empty((len(recorded)-1,4))
    delay=np.full(3,VDC);memory=np.zeros(4);accum=np.zeros(3);phase=np.zeros(4)
    for tick in range(len(recorded)):
        values[tick,:3]=state[4:7];values[tick,3:]=state[:4]
        if tick==len(recorded)-1:
            break
        if tick%500==0:
            err=VDC-delay
            raw=init[2:5]+KP*err+KI*accum
            phase[1:]=np.clip(raw,-.85,.85)
            accum+=(err+(phase[1:]-raw)/KP)/FS
            delay=state[4:7].copy()
        a=(tick%500/500.-phase/(2*np.pi))%1.
        gate=np.where(a<.5,1.,-1.)
        blank=(a<.0024)|((a>=.5)&(a<.5024))
        for k in range(4):
            if blank[k]:gate[k]=-np.sign(memory[k])
        gates[tick]=gate
        if use_scope:gate=recorded[tick]
        memory=state[:4].copy()
        load=init[9:12] if tick<35000 else init[15:18]
        battery=init[12:15] if tick<35000 else init[18:21]
        h=dt/substeps
        for j in range(substeps):
            d1=derivative(state,gate,load,battery)
            d2=derivative(state+d1*(h*.5),gate,load,battery)
            d3=derivative(state+d2*(h*.5),gate,load,battery)
            d4=derivative(state+d3*h,gate,load,battery)
            state+=h/6*(d1+2*d2+2*d3+d4)
    return values,gates


def means(x):
    return (.5*(x[:-1]+x[1:])).reshape(240,500,-1).mean(1)


def metrics(ref,estimate,zero):
    err=estimate-ref
    scale=np.sqrt(np.mean((ref-zero)**2))
    return (np.mean(abs(err)),np.sqrt(np.mean(err**2)),max(abs(err)),scale,
            100.*np.sqrt(np.mean(err**2))/scale if scale>1.e-13 else np.nan)


def run():
    rows=[];cases={};ripple=[]
    for case in (1,2):
        init=np.loadtxt(OUT/f"closed_init_{case}.csv",delimiter=",")
        refs={n:loadmat(OUT/f"metered_carrier_{case}_{n:03d}ns.mat")["output"] for n in (100,50,25)}
        signal=refs[25];times=signal[:,0]
        if len(signal)!=120001 or max(abs(times-np.arange(len(times))*1.e-7))>1e-12:
            raise ArithmeticError("Independent meter sample grid")
        base=signal[:,5:12]
        for n,source in refs.items():
            if source.shape!=signal.shape or not np.array_equal(source[:,0].round(13),times.round(13)):
                raise ArithmeticError("Cross-solver scope clock mismatch")
        opened,_=integrate(init,signal[:,1:5],True,2)
        auto,gate=integrate(init,signal[:,1:5],False,2)
        reviewed,_=integrate(init,signal[:,1:5],False,1)
        if abs(reviewed-auto).max()>1.e-5:raise ArithmeticError("RK4 gate-clock refinement inconsistent")
        equal_gate=(gate!=signal[:-1,1:5]).sum(0)
        estimates={"Independent gate-driven":opened,"Independent closed loop":auto,
                   "Simscape 50 ns":refs[50][:,5:12],"Simscape 100 ns":refs[100][:,5:12]}
        original=np.load(OUT/"averaged_independent_windows.npz")[f"case{case}"]
        av=means(base)
        for j in range(3):
            rows.append((case,"Continuous averaged model","carrier mean","ABC"[j],"V",
                         *metrics(av[:,j],original[:,4+j],VDC),len(av),0))
        for method,values in estimates.items():
            mean=means(values)
            for k in range(len(av)):
                span=slice(500*k,500*(k+1)+1)
                real=base[span,:3]-av[k,:3]
                model=values[span,:3]-mean[k,:3]
                err=np.trapz((model-real)**2,dx=1.e-7,axis=0)
                scale=np.trapz(real**2,dx=1.e-7,axis=0)
                for j in range(3):
                    ripple.append((case,method,k,"ABC"[j],scale[j],err[j],np.ptp(real[:,j]),np.ptp(model[:,j])))
            for j in range(7):
                unit="V" if j<3 else "A";tag="ABCPABC"[j];zero=VDC if j<3 else 0.
                rows.append((case,method,"instantaneous",tag,unit,*metrics(base[:,j],values[:,j],zero),len(base),int(equal_gate.sum())))
                if j<3:
                    rows.append((case,method,"carrier mean",tag,unit,*metrics(av[:,j],mean[:,j],zero),len(av),int(equal_gate.sum())))
        cases[f"case{case}_mean"]=np.c_[(np.arange(240)+.5)/FS,av[:,:3],means(auto)[:,:3],means(opened)[:,:3],original[:,4:7]]
        cases[f"case{case}_raw"]=np.c_[times,base,auto,opened]
    pd.DataFrame(rows,columns="case model observable port unit MAE RMSE peak reference_rms relative_percent samples independent_gate_mismatch".split()).to_csv(OUT/"r20_clock_error_by_port.csv",index=False)
    pd.DataFrame(ripple,columns="case model carrier port reference_ac_V2s error_ac_V2s reference_pp_V estimated_pp_V".split()).to_csv(OUT/"r20_clocked_ripple_energy.csv",index=False)
    np.savez_compressed(OUT/"r20_metered_validation.npz",**cases)

if __name__=="__main__":run()
