"""Closed-loop six-input frequency-response identification with simultaneous nonlinear excitations.

Each block contains all six DFT-coded experiments. Detection lines have zero
input by construction. The fitted transfer matrix, distortion and conditioning
are reported separately. Exact discrete-time predictions account for end-of-step
sampling, the zero-order hold and the digital sample clock.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.linalg import expm
from threadpoolctl import threadpool_limits

from bus_integrator import step_trbdf
from electrical import B, CELLS, FS, VDC, BusModel
from inputs import OUT
from stack_emt import njit


@dataclass(frozen=True)
class SweepDesign:
    samples: int=2048
    dt: float=.001
    channels: int=6
    repeats: int=2
    settle_cycles: int=4
    substeps: int=3

    def frequencies(self):
        # Odd lines are used for excitation, approximately logarithmic at the
        # top end; the first 13 harmonics are all resolved consecutively.
        desired=np.r_[np.arange(1,28,2),np.geomspace(29.,339.,59)]
        harmonics=np.unique((2*np.rint((desired-1.)*.5)+1).astype(int))
        return harmonics[harmonics<self.samples//2]

    def diagnostic_lines(self):
        active=self.frequencies()
        grid=np.arange(1,active[-1]+1)
        even=grid[grid%2==0]
        unused=np.setdiff1d(grid[grid%2==1],active)
        return even,unused

    def physical_hz(self,indices):
        return np.asarray(indices)/(self.dt*self.samples)


def coded_excitation(design,seed,rms):
    k=design.frequencies()
    d=design.channels
    stream=np.random.default_rng(seed)
    # Independent common phases discourage synchronous peaks. Phase coding
    # across rows and input channels has an exactly known condition number.
    phases=stream.uniform(0.,2*np.pi,size=(design.repeats,len(k),d))
    codes=np.exp(2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)
    one_rms=rms/np.sqrt(len(k))
    for block,theta in enumerate(phases):
        for row in range(d):
            X=np.zeros((design.samples//2+1,d),dtype=complex)
            phasor=one_rms*np.exp(1j*theta)*codes[row][None,:]
            X[k]=phasor*(design.samples/np.sqrt(2))
            signal=np.fft.irfft(X,n=design.samples,axis=0)
            if np.max(abs(signal.mean(axis=0)))>1.e-9:
                raise ArithmeticError("The identification sequence has an unintended DC bias.")
            if np.max(abs(np.sqrt(np.mean(signal**2,axis=0))-rms))>1.e-7:
                raise ArithmeticError("Incorrect power normalization in the multisine source.")
            yield block,row,signal


@njit(cache=True)
def record_periods(initial,dc_load,dc_battery,phi,signal,dt,substeps,cycles):
    n=signal.shape[0]
    output=np.empty((n,3))
    previous=np.empty((n,3))
    state=initial.copy()
    scratch=np.empty((3,12))
    work=np.empty((14,3))
    gain=-CELLS*B/(2.*np.pi*FS)
    peak=0.
    difference=0.
    for cycle in range(cycles):
        for i in range(n):
            load=dc_load+signal[i,:3]
            battery=dc_battery+signal[i,3:]
            for j in range(substeps):
                iterations=step_trbdf(state,load,battery,phi,dt/substeps,scratch,work,gain)
                if iterations<0:
                    raise ValueError("Multisine excitation reached a failed integration stage.")
            for j in range(3):
                if cycle==cycles-2:
                    previous[i,j]=state[j]-VDC
                if cycle==cycles-1:
                    output[i,j]=state[j]-VDC
                    difference=max(difference,abs(output[i,j]-previous[i,j]))
                    peak=max(peak,abs(output[i,j]))
    return output,difference,peak


def end_sample_prediction(model,frequencies,dt):
    nx,nu=model.B.shape
    joint=np.zeros((nx+nu,nx+nu))
    joint[:nx,:nx]=model.A
    joint[:nx,nx:]=model.B
    discrete=expm(joint*dt)
    A=discrete[:nx,:nx]
    Bz=discrete[:nx,nx:]
    gains=[]
    for f in frequencies:
        z=np.exp(2j*np.pi*f*dt)
        # y[n] is measured at the end of the hold applied to command u[n].
        gains.append((z*np.linalg.solve(z*np.eye(nx)-A,Bz))[:3])
    return np.stack(gains)


def rms_spectrum(series):
    n=len(series)
    f=np.fft.rfft(series-series.mean(axis=0),axis=0)/n
    weights=np.full(len(f),np.sqrt(2.))
    weights[0]=1.
    if n%2==0:
        weights[-1]=1.
    out=f*weights[:,None]
    actual=np.sum(abs(out)**2,axis=0)
    if not np.allclose(actual,np.var(series,axis=0),rtol=5.e-12,atol=1.e-15):
        raise ArithmeticError("Parseval mismatch in identification.")
    return out


@dataclass
class FrequencyFit:
    estimate: np.ndarray
    rank: np.ndarray
    condition: np.ndarray
    multiple_coherence: np.ndarray
    residual_rms: np.ndarray
    replication_error: np.ndarray


def least_squares_phasor(X,Y):
    # Rows are independent experiments, columns are input channels. The Y = X Gᵀ
    # convention uses a transpose on the fitted physical map, not its conjugate.
    u,s,vh=np.linalg.svd(X,full_matrices=False)
    tol=np.max(X.shape)*np.finfo(float).eps*s[0]
    keep=s>tol
    if keep.sum()!=X.shape[1]:
        raise ArithmeticError("The excited input directions do not identify a complete matrix.")
    H=(vh[keep].conj().T@((u[:,keep].conj().T@Y)/s[keep,None])).T
    return H,float(s[0]/s[-1])


def fit_matrix(input_fft,output_fft,design):
    active=design.frequencies()
    G=[]
    rank=[]
    conditions=[]
    cohs=[]
    res=[]
    block_errors=[]
    for k in active:
        x=input_fft[:,:,k,:]
        y=output_fft[:,:,k,:]
        full_x=x.reshape(-1,x.shape[-1])
        full_y=y.reshape(-1,y.shape[-1])
        estimated,condition=least_squares_phasor(full_x,full_y)
        predicted=full_x@estimated.T
        residual=full_y-predicted
        energy=np.sum(abs(full_y)**2,axis=0)
        fraction=np.divide(np.sum(abs(residual)**2,axis=0),energy,
                           out=np.zeros_like(energy),where=energy>1.e-25)
        blocks=np.array([least_squares_phasor(xx,yy)[0] for xx,yy in zip(x,y)])
        error=np.sqrt((abs(blocks-estimated[None,:,:])**2).sum(axis=0)/
                      (design.repeats*(design.repeats-1)))
        rank.append(np.linalg.matrix_rank(full_x))
        conditions.append(condition)
        G.append(estimated)
        cohs.append(np.clip(1.-fraction,0.,1.))
        res.append(np.sqrt(np.mean(abs(residual)**2,axis=0)))
        block_errors.append(error)
    return FrequencyFit(np.asarray(G),np.asarray(rank),np.asarray(conditions),np.asarray(cohs),
                        np.asarray(res),np.asarray(block_errors))


def run_case(design,day,slot,level,seed):
    load=day["load"][slot]*1000.
    # The identification actuator is biased to 80% of the scheduled battery
    # command so that symmetric perturbations stay inside its physical nameplate.
    battery=.8*day["battery"][slot]*1000.
    model=BusModel(load,battery)
    n=design.samples
    xspec=np.zeros((design.repeats,design.channels,n//2+1,6),complex)
    yspec=np.zeros((design.repeats,design.channels,n//2+1,3),complex)
    periodic_error=[]
    peak_volt=[]
    crests=[]
    for block,row,signal in coded_excitation(design,seed,level):
        if np.any(np.abs(battery+signal[:,3:])>100000.):
            raise ValueError("The simultaneous BESS injection exceeds its nameplate.")
        if np.min(load+signal[:,:3])<=0.:
            raise ValueError("Excitation generates a negative compute load.")
        response,err,peak=record_periods(model.x,load,battery,model.phi,signal,design.dt,
                                         design.substeps,design.settle_cycles)
        xspec[block,row]=rms_spectrum(signal)
        yspec[block,row]=rms_spectrum(response)
        periodic_error.append(err)
        peak_volt.append(peak)
        crests.append(np.max(np.abs(signal),axis=0)/level)
    if np.max(periodic_error)>3.e-5:
        raise ArithmeticError("Insufficient settling before the last identification period.")
    fit=fit_matrix(xspec,yspec,design)
    harmonics=design.frequencies()
    hz=design.physical_hz(harmonics)
    independent=end_sample_prediction(model,hz,design.dt)
    errors=fit.estimate-independent
    even,odd=design.diagnostic_lines()
    if np.max(abs(xspec[:,:,np.r_[even,odd],:]))>1.e-6:
        raise ArithmeticError("Source leakage invalidates the nonlinear-distortion probe.")
    observed=np.sum(abs(yspec[:,:,harmonics,:])**2,axis=(0,1,2))
    even_fraction=np.sum(abs(yspec[:,:,even,:])**2,axis=(0,1,2))/observed
    odd_fraction=np.sum(abs(yspec[:,:,odd,:])**2,axis=(0,1,2))/observed
    summary=dict(slot=slot,amplitude_W=level,bins=len(harmonics),experiments=design.repeats*6,
                 highest_crest=max(np.ravel(crests)),end_period_difference_V=max(periodic_error),
                 peak_perturbation_V=max(peak_volt),minimum_rank=int(min(fit.rank)),
                 maximum_condition=max(fit.condition),minimum_coherence=fit.multiple_coherence.min(),
                 even_distortion_ratio=even_fraction.max(),odd_detection_ratio=odd_fraction.max(),
                 matrix_relative_error=np.linalg.norm(errors)/np.linalg.norm(independent),
                 max_entry_error_mV_kW=np.max(abs(errors))*1.e6)
    rows=[]
    for f,o,i in product(range(len(hz)),range(3),range(6)):
        truth=independent[f,o,i]
        result=fit.estimate[f,o,i]
        rel=abs(result-truth)/max(abs(truth),1.e-14)
        angle=np.angle(result*np.conj(truth),deg=True)
        rows.append(dict(slot=slot,rms_input_W=level,frequency_Hz=hz[f],input_port=i+1,output_port=o+1,
                         predicted_mV_kW=1.e6*abs(truth),identified_mV_kW=1.e6*abs(result),
                         signed_magnitude_error_mV_kW=1.e6*(abs(result)-abs(truth)),
                         model_phase_deg=np.angle(truth,deg=True),identified_phase_deg=np.angle(result,deg=True),
                         phase_lag_error_deg=angle,complex_relative_error=rel,
                         replication_se_mV_kW=1.e6*fit.replication_error[f,o,i],
                         unexplained_mV=1000.*fit.residual_rms[f,o],coherence=fit.multiple_coherence[f,o]))
    return summary,rows


def study(tag="M4",prefix=""):
    design=SweepDesign()
    day=dict(np.load(OUT/f"day_{tag}.npz"))
    summaries=[]
    values=[]
    for slot,level in product((48,96,168,216),(450.,1800.)):
        summary,rows=run_case(design,day,slot,level,seed=29100+slot)
        summaries.append(summary)
        values.extend(rows)
        print(slot,level,summary["matrix_relative_error"],flush=True)
    pd.DataFrame(summaries).to_csv(OUT/(prefix+"multisine_fit_quality.csv"),index=False)
    pd.DataFrame(values).to_csv(OUT/(prefix+"multisine_channels.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        study()
