"""Fast bank allocation using the surviving-pair energy required by the issued recovery plan."""
import numpy as np
from scipy.signal import welch

from inputs import OUT
from preventive_voltage_response import derive_floors


def tracks_recovery(tag):
    from r5_causal_bank_control import CONTROL, VARIANTS
    return any(schedule==tag and CONTROL.get(variant)=="exchange_floor"
               for variant,schedule in VARIANTS.items())


def energy_margin(energy, floors):
    return (energy.sum(axis=-1,keepdims=True)-energy-floors).min(axis=0)


def candidates(plant,hardware,wave,anchors):
    src=plant.src
    slot=slice(src.slot,src.slot+1)
    state={k:src.day[k][slot] for k in ("seats","pending")}
    with np.load(OUT/"day_input.npz") as data:
        floors=derive_floors(state,data["inference"][slot])[0][0]
    baseline=hardware.energy(np.zeros_like(wave))
    margin=energy_margin(np.vstack((hardware.initial,baseline)),floors)
    if margin.min()<-1.e-7:
        raise ValueError("Day schedule spends the contingency reserve during this waveform")
    # Each bank must protect both outages for which it remains connected.
    # Normalize by one full-power sample of bank energy, so a tight floor
    # remains well-defined even when the initial schedule has no spare energy.
    spare=np.min(np.where(np.eye(3,dtype=bool),np.inf,margin[None,:]),axis=1)
    spare=np.maximum(spare,hardware.power*src.dt/(3600.*hardware.eff))
    weights=np.mean(spare)/spare
    # Keep each designed bank command and correct its remaining PCC error.
    # The minimum-norm correction accounts for incremental bridge/bus ripple
    # and the energy that must survive each single-port fault.
    band=(src.freq>=.25)&(src.freq<10.)
    channel=plant.channel[band]
    grid=channel[:,0]
    internal=channel[:,1:,3:]/np.r_[np.full(3,.1),np.full(4,2.)][None,:,None]
    penalty=internal.conj().transpose(0,2,1)@internal+np.diag((.030*weights)**2)[None]
    direction=np.linalg.solve(penalty,grid[:,3:].conj())
    denominator=np.einsum("fp,fp->f",grid[:,3:],direction).real
    if (denominator<=1e-14).any():
        raise ArithmeticError("No grid-controllable storage channel inside the target band")
    unit=direction/denominator[:,None]
    load=np.fft.rfft(wave,axis=0)
    direct=np.einsum("fp,fp->f",grid[:,:3],load[band])
    corrected={}
    for name,anchor in anchors.items():
        action=np.fft.rfft(anchor,axis=0)
        residual=direct+np.einsum("fp,fp->f",grid[:,3:],action[band])
        action[band]-=residual[:,None]*unit
        error=direct+np.einsum("fp,fp->f",grid[:,3:],action[band])
        scale=np.maximum(1.,abs(direct)+np.sum(abs(grid[:,3:]*action[band]),axis=1))
        if np.any(abs(error)>1.e-10*scale):
            continue
        trial=np.fft.irfft(action,n=src.n,axis=0)
        if hardware.guards(trial).min()>=-1e-8:
            corrected[name+" with survivor reserve"]=trial
    return corrected,floors


def band_energy(signal,dt):
    freq,psd=welch(signal,fs=1/dt,nperseg=2048,noverlap=1536)
    band=(freq>=.25)&(freq<10.)
    return 300.*np.sum(psd[band])*(freq[1]-freq[0])
