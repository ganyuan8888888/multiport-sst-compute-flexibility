"""Group a tariff forecast into contiguous import bids and dispatch a short causal startup horizon."""
import numpy as np

from current_economic_recourse import storage_plan
from r5_batch_bridge import dc_losses


def breakpoints(hourly,first,count):
    observed=np.asarray(hourly[first:],dtype=float)
    n=len(observed)
    count=min(count,n)
    total=np.r_[0.,np.cumsum(observed)]
    squares=np.r_[0.,np.cumsum(observed**2)]
    value=np.full((count+1,n+1),np.inf)
    parent=np.zeros((count+1,n+1),dtype=int)
    value[0,0]=0.
    for k in range(1,count+1):
        for right in range(k,n+1):
            left=np.arange(k-1,right)
            residual=squares[right]-squares[left]-(total[right]-total[left])**2/(right-left)
            options=value[k-1,left]+residual
            chosen=int(np.argmin(options))
            value[k,right]=options[chosen]
            parent[k,right]=left[chosen]
    divisions=[]
    r=n
    for k in range(count,1,-1):
        r=parent[k,r]
        divisions.append(r+first)
    return np.array(sorted(divisions),dtype=int)


def thermal_split(load,curves):
    # Settle the complete bridge model for each candidate power allocation.
    # After 12 five-minute steps the five-minute heat-sink pole is below 3e-9.
    shares=[]
    for a in np.linspace(.23,.43,11):
        for b in np.linspace(.23,.43,11):
            if .18<=1.-a-b<=.50:shares.append((a,b,1.-a-b))
    shares=np.asarray(shares)
    total=np.mean(load.sum(1))
    watts=[];peaks=[]
    for factor in (.85,1.,1.15):
        levels=np.repeat(shares*total*factor,12,axis=0)
        loss,temperature=dc_losses(levels,curves)
        watts.append(loss[11::12]);peaks.append(temperature[11::12].max(axis=(1,2)))
    hottest=np.max(peaks,axis=0);loss=np.mean(watts,axis=0)
    return shares[np.lexsort((loss,hottest))[0]]


def operating_envelope(load,curves):
    # Preserve the range of the forecast's hourly operating points. Intrahour
    # load swings can be shifted by the three banks without requiring a more
    # extreme persistent SST operating point during electricity arbitrage.
    hourly=load.reshape(-1,12,3).mean(1)
    losses=dc_losses(np.repeat(hourly,12,axis=0),curves)[0].reshape(-1,12).mean(1)
    demand=hourly.sum(1)+losses
    return float(demand.min()),float(demand.max())


def feeder_floor(forecast,bg):
    # At light feeder demand the nearest load bus can still overvolt at full
    # reactive absorption. Bid active import through the storage converter.
    return np.where(bg<=np.quantile(bg,.10),forecast.sum(axis=1).mean(),-np.inf)


def startup_dispatch(forecast,price,curves,floors,commit,feeder_service=False):
    # Optimize twice the committed horizon. The remaining energy at that horizon
    # returns to its initial value, so a second issue is never funded by free energy.
    horizon=min((3 if feeder_service else 2)*commit,len(price))
    load=forecast[:horizon]
    tariff=price[:horizon]
    reference=load.sum(axis=1)
    loss=dc_losses(load,curves)[0]
    cap=1.45*load.mean()
    edges=np.arange(11,horizon-1,12)
    edges=edges[np.argsort(-abs(np.diff(tariff))[edges],kind="stable")[:int(.05*(horizon-1))]]
    options=dict(min_bank_kWh=43.5,ordinary_grid_step=.002,step_windows=edges)
    if feeder_service:
        from network import background
        lower=feeder_floor(forecast,background())[:horizon]
        # Keep the commitment boundary exchangeable when the low-demand service ends.
        splits=np.flatnonzero(np.isfinite(lower[:-1])!=np.isfinite(lower[1:]))
        edges=[*splits,*[int(i) for i in edges if i not in splits]]
        options.update(grid_envelope=(lower,np.inf),step_windows=np.array(edges[:int(.05*(horizon-1))],int))
    raw,why=storage_plan(load,tariff,dict(pg=reference+loss),loss,cap,"cash",floors[:horizon],**options)
    if raw is None:return None,why
    bank=raw[0]
    loss=dc_losses(load-bank,curves)[0]
    fixed,why=storage_plan(load,tariff,dict(pg=reference+loss),loss,cap,"current",floors[:horizon],
                           cash_limit=raw[2]+.15,**options)
    result=raw if fixed is None else fixed
    return (result[0],result[1],load),None
