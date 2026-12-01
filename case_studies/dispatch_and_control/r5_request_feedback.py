"""Causal one-second correction of initial inference-duty forecast errors with cyclic reissue."""
import numpy as np
import pandas as pd
from dispatch import ETA
from inputs import OUT


def startup_meter(slots):
    end=slots*300.
    records=pd.read_parquet(OUT/"r5_causal_inference_requests.parquet",
                            columns=["port","prefill_start_s","finish_s"],
                            filters=[("prefill_start_s","<",end)])
    starts=np.zeros((int(end),3))
    edges=np.arange(int(end)+1,dtype=float)
    for p,g in records.groupby("port"):
        on=np.sort(g.prefill_start_s.to_numpy())
        off=np.sort(g.finish_s.to_numpy())
        ticks=np.unique(np.clip(np.r_[edges,on,off],0,end))
        left=ticks[:-1]
        active=np.searchsorted(on,left,side="right")>np.searchsorted(off,left,side="right")
        starts[:,int(p)]=np.bincount(left.astype(int),np.diff(ticks)*active,minlength=int(end))
    return starts


def correct_first(battery,forecast,observations,seats,active,floor=43.5):
    n=len(observations)//300
    if observations.shape!=(300*n,3):raise ValueError("Incomplete startup meter")
    if n:
        # The one-second regulator is memoryless while there is at least one full
        # power step of energy headroom. Prove that condition on the integrated
        # trajectory before returning the vectorized water-filling solution.
        nominal=np.repeat(battery[:n],300,axis=0)
        signs=np.sign(battery[:n])
        for k in range(n):
            idle=np.flatnonzero(abs(battery[k])<1.e-8)
            if len(idle)==1:
                signs[k,idle]=-1.
                signs[k,idle]=1. if np.all(signs[k]<=0.) else -1.
            elif len(idle):
                signs[k,idle]=np.where(np.arange(len(idle))%2,1.,-1.)
        signs=np.repeat(signs,300,axis=0)
        low=np.where(signs<0,-100.,0.);high=np.where(signs>0,100.,0.)
        lagged=np.vstack((np.zeros((1,3)),observations[:-1]))
        correction=(np.repeat(.86*seats[:n]*active,300,axis=0)*(lagged-np.repeat(forecast[:n],300,axis=0))).sum(1)
        correction[0]=0.
        requested=np.clip(nominal,low,high)
        residual=correction+nominal.sum(1)-requested.sum(1)
        room=np.where(residual[:,None]>=0,high-requested,requested-low)
        share=np.minimum(1.,abs(residual)/np.maximum(1.e-12,room.sum(1)))
        candidate=requested+(np.sign(residual)*share)[:,None]*room
        states=100.-np.cumsum(np.where(candidate>=0,candidate/ETA,candidate*ETA)/3600.,axis=0)
        step=100./(3600.*ETA)
        if floor+step<min(100.,states.min()) and max(100.,states.max())<178.-step:
            return candidate.reshape(n,300,3).mean(1),states[299::300],candidate
    return correct_at_limits(battery,forecast,observations,seats,active,floor)


def correct_at_limits(battery,forecast,observations,seats,active,floor=43.5):
    n=len(observations)//300
    soc=np.full(3,100.)
    commands=np.empty_like(observations)
    energies=[];previous=np.zeros(3)
    for t,measurement in enumerate(observations):
        slot=t//300;scheduled=battery[slot]
        # Active power from the preceding 1 s sample is observable. Future arrivals
        # and request lengths are unavailable to the terminal controller.
        correction=np.dot(.86*seats[slot]*active,previous-forecast[slot])
        if t==0:correction=0.
        previous=measurement
        # Preserve each bank's direction within a settlement interval, including
        # through rest. This makes the 5 min signed-energy aggregate exact.
        sign=np.sign(scheduled)
        zero=np.flatnonzero(abs(scheduled)<1.e-8)
        if len(zero):
            sign[zero]=np.where(np.arange(len(zero))%2,1.,-1.)
            if len(zero)==1:sign[zero]=1. if np.all(sign[sign!=0]<=0) else -1.
        low=np.where(sign<0.,-100.,0.)
        high=np.where(sign>0.,100.,0.)
        low=np.maximum(low,-(178.-soc)*3600./ETA)
        high=np.minimum(high,(soc-floor)*3600.*ETA)
        request=np.clip(scheduled,low,high)
        residual=correction+scheduled.sum()-request.sum()
        # Water filling saturates at power/SOC bounds before using another bank.
        for _ in range(3):
            room=(high-request) if residual>=0. else (request-low)
            fraction=min(1.,abs(residual)/max(1.e-12,room.sum()))
            request+=np.sign(residual)*fraction*room
            residual=scheduled.sum()+correction-request.sum()
        commands[t]=request
        soc-=np.where(request>=0.,request/ETA,request*ETA)/3600.
        if t%300==299:energies.append(soc.copy())
    avg=commands.reshape(n,300,3).mean(1)
    energy=np.asarray(energies)
    derived=100.-np.cumsum(np.where(avg>=0.,avg/ETA,avg*ETA)/12.,axis=0)
    if (abs(energy-derived).max()>1.e-7 or abs(commands).max()>100.+1.e-7 or
            abs(np.diff(commands,axis=0)).max()>400.+1.e-7 or energy.min()<floor-1.e-6):
        raise ArithmeticError("One-second storage response disagrees with settlement")
    return avg,energy,commands
