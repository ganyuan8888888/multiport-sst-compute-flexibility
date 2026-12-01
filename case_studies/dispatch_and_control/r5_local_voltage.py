"""Restore the low-load feeder voltage with a short, energy-neutral bank exchange."""
import numpy as np

from dispatch import ETA
from feeder_voltage_experiment import saturation
from inputs import DT
from network import background, select_node, sweep
from r5_batch_bridge import dc_losses
from r5_routed_dispatch import standby
from standby_gang_predecessor import SLOTS


def upper_voltage(p,bg,node):
    q=saturation(p,np.full(len(p),-1600.),bg,node,1.04)
    return sweep(bg,p,q,node)[0][:,1:].max(1)


def correct(load,bank,energy,price,floors,start,curves):
    bg=background();node=select_node()[0]
    net=load-bank
    losses=dc_losses(net,curves)[0]
    metered=net.sum(1)+losses+standby("M4",{})
    # The feeder's attainable maximum voltage at average import sets the
    # operating reference. The already executed prefix stays committed.
    v=upper_voltage(metered,bg,node)
    ref=upper_voltage(np.full(len(v),metered.mean()),bg,node).max()
    limit=max(v[:start].max(),ref)
    gradient=upper_voltage(metered+2.,bg,node)-v
    need=np.maximum(v-limit,0.)/np.maximum(-gradient/2.,1e-9)
    need[:start]=0.
    fixed=np.zeros(len(bank),bool)
    for t in SLOTS:fixed[max(0,t-1):t+2]=True
    fixed[168]=True
    shared_floor=np.broadcast_to(floors,bank.shape)
    base_peak=np.max(abs(net))
    issued=bank.copy();stored=energy.copy()
    blocked=np.zeros(len(bank),bool)
    for t in np.argsort(-need):
        if need[t]<.01:break
        if fixed[t] or blocked[t]:continue
        idx=np.arange(t+1,min(t+12,len(issued)))
        idx=idx[(price[idx]==price[t]) & ~fixed[idx] & ~blocked[idx] & (v[idx]<limit-5e-6) & (need[idx]<.01)]
        if len(idx)<2:continue
        # Retire the exchange over the same price block. No new energy is
        # available after the block, and no heat or SOC history is reset.
        ports=np.maximum(0.,base_peak-(load[t]-issued[t]))
        if ports.sum()<1.:continue
        weights=ports/ports.sum()
        for fraction in (1.,.5,.25):
            trial=issued.copy()
            extra=weights*need[t]*fraction
            trial[t]-=extra
            draw=np.where(issued>=0.,issued/ETA,issued*ETA)
            d=np.where(trial[t]>=0.,trial[t]/ETA,trial[t]*ETA)-draw[t]
            shifted=draw[idx]-d/len(idx)
            trial[idx]=np.where(shifted>=0.,shifted*ETA,shifted/ETA)
            soc=100.-DT*np.cumsum(np.where(trial>=0.,trial/ETA,trial*ETA),axis=0)
            if (np.max(abs(trial))>100.+1e-8 or np.min(soc)<43.5-1e-8 or np.max(soc)>178.+1e-8
                    or np.max(abs(soc[-1]-100.))>1e-7 or np.max(abs(load-trial))>base_peak+1e-7):continue
            healthy=soc.sum(1,keepdims=True)-soc
            if np.any(healthy<shared_floor-1e-8) or np.any(healthy[:-1]<shared_floor[1:]-1e-8):continue
            revised=(load-trial).sum(1)+dc_losses(load-trial,curves)[0]+standby("M4",{})
            high=upper_voltage(revised,bg,node)
            if high[t]<v[t]-1e-9 and high[idx].max()<=max(limit,v[idx].max())+1e-9:
                issued,stored,v=trial,soc,high;blocked[idx]=True
                break
    return issued,stored
