"""Fit causal, hardware-specific power maps on disjoint instrumented training sessions."""
from pathlib import Path
from zipfile import ZipFile
import re
import numpy as np
import pandas as pd
from scipy.signal import lfilter,welch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from inputs import OUT,DATA

def load_session(archive,entry,kind):
    def needed(s):
        return s in ("timestamp","cpu_utilization_percent") or bool(re.fullmatch(r"gpu\d+_(utilization_percent|mem_utilization|mem_used_MB|power_W)",s))
    df=pd.read_csv(archive.open(entry),usecols=needed)
    clock=pd.to_datetime(df.timestamp,format="mixed").astype("int64").to_numpy()/1e9
    u=df.filter(regex=r"gpu\d+_utilization_percent$").to_numpy()/100
    m=df.filter(regex=r"gpu\d+_mem_utilization$").to_numpy()/100
    capacity=df.filter(regex=r"_mem_used_MB$").to_numpy()/1024.
    watts=df.filter(regex=r"_power_W$").to_numpy()
    v=np.column_stack([u.mean(1),u.std(1),m.mean(1),m.std(1),capacity.mean(1),df.cpu_utilization_percent/100.,watts.sum(1)/1000.])
    ok=np.isfinite(v).all(1)&np.isfinite(clock)
    clock=clock[ok];v=v[ok];unique=np.r_[True,np.diff(clock)>0]
    clock=clock[unique];v=v[unique];clock-=clock[0];dt=float(np.median(np.diff(clock)))
    t=np.arange(0.,clock[-1],dt)
    u,s,m,ms,gb,cpu,y=[np.interp(t,clock,a) for a in v.T]
    features=[u,s,m,ms,gb,cpu,np.full(len(t),float(kind=="LLM"))]
    for field in (u,m,cpu):
        for tau in (.12,.65,2.8):
            a=np.exp(-dt/tau)
            features.append(lfilter([1.-a],[1,-a],field,zi=[a*field[0]])[0])
    return t,np.array(features,dtype=np.float32).T,y,dt

def spectral(y,pred,dt):
    size=min(1024,len(y))
    f,s=welch(y,1/dt,nperseg=size);_,m=welch(pred,1/dt,nperseg=size)
    sel=(f>=.25)&(f<=min(10.,f[-1]))
    e=np.trapz(s[sel],f[sel]);ep=np.trapz(m[sel],f[sel])
    return f[1+np.argmax(s[1:])],f[1+np.argmax(m[1:])],e,ep

def run():
    meta=pd.read_csv(OUT/"sessions.csv")
    if meta.archive_crc32.duplicated().any():raise ValueError("Session crosses a split")
    totals=[];report=[];cal=[];native={}
    with ZipFile(DATA/"training.zip") as z:
        by_crc={f.CRC:f for f in z.infolist()}
        for hw,group in meta.groupby("hardware"):
            X=[];Y=[]
            for r in group[group.split=="fit"].itertuples():
                _,x,y,_=load_session(z,by_crc[r.archive_crc32],r.task)
                take=np.linspace(0,len(y)-1,min(7000,len(y)),dtype=int)
                X.append(x[take]);Y.append(y[take])
            xx=np.vstack(X);yy=np.concatenate(Y)
            models=[]
            for leaf in (7,15,31):
                model=HistGradientBoostingRegressor(max_leaf_nodes=leaf,max_iter=130,min_samples_leaf=55,
                        l2_regularization=1.,early_stopping=False,random_state=1325)
                model.fit(xx,yy);models.append((leaf,model))
            dev={l:[] for l,_ in models}
            for r in group[group.split=="validation"].itertuples():
                _,x,y,_=load_session(z,by_crc[r.archive_crc32],r.task)
                for leaf,model in models:dev[leaf].append(np.mean((model.predict(x)-y)**2)/np.mean(y*y))
            leaf,model=min(models,key=lambda pair:np.mean(dev[pair[0]]))
            cal.extend(dict(hardware=hw,leaves=k,validation_mean_relative_MSE=np.mean(v),selected=(k==leaf)) for k,v in dev.items())
            residuals=[];truths=[]
            for r in group[group.split=="test"].itertuples():
                t,x,y,dt=load_session(z,by_crc[r.archive_crc32],r.task)
                yhat=model.predict(x);err=yhat-y
                ftrue,fpred,eb,ep=spectral(y,yhat,dt)
                report.append(dict(hardware=hw,task=r.task,archive_crc32=r.archive_crc32,n=len(t),dt=dt,
                    MAE_kW=abs(err).mean(),RMSE_kW=np.sqrt(np.mean(err**2)),mean_bias_kW=err.mean(),
                    max_abs_kW=max(abs(err)),peak_error_kW=yhat.max()-y.max(),ripple_sd_error_kW=yhat.std()-y.std(),
                    measured_peak_Hz=ftrue,predicted_peak_Hz=fpred,measured_band_kW2=eb,predicted_band_kW2=ep))
                residuals.append(err);truths.append(y)
                tag=hw+"_"+r.task
                if tag+"_t" not in native:
                    n=1023
                    start=n*int(np.argmax([np.ptp(y[j:j+n]) for j in range(0,len(y)-n,n)]));s=slice(start,start+n)
                    for name,val in (("t",t[s]-t[start]),("y",y[s]),("pred",yhat[s]),("util",x[s,0])):
                        native[tag+"_"+name]=val
            err=np.concatenate(residuals);y=np.concatenate(truths)
            totals.append(dict(hardware=hw,samples=len(err),MAE_kW=abs(err).mean(),RMSE_kW=np.sqrt(np.mean(err**2)),
                          max_abs_kW=max(abs(err)),relative_percent=100*np.linalg.norm(err)/np.linalg.norm(y)))
    pd.DataFrame(cal).to_csv(OUT/"workload_map_development.csv",index=False)
    pd.DataFrame(report).to_csv(OUT/"workload_map_test_sessions.csv",index=False)
    pd.DataFrame(totals).to_csv(OUT/"workload_map_test_metrics.csv",index=False)
    np.savez_compressed(OUT/"telemetry_stage_heldout.npz",**native)
    print(pd.DataFrame(totals).to_string(index=False),flush=True)
if __name__=="__main__":
    with threadpool_limits(1):run()
