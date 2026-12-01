"""Split distinct measured sessions before fitting. Generate reproducible workload admissions."""
from pathlib import Path
import json, zipfile, tarfile, re, warnings
import numpy as np
import pandas as pd
from scipy.signal import lfilter, welch
from scipy.optimize import lsq_linear
from study_paths import ROOT, DATA, OUT
NT=288; DT=1/12
def writej(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,default=lambda y:y.tolist() if isinstance(y,np.ndarray) else y.item()),encoding='utf8')
def feature(u,m,dt):
    def smooth(tau):
        a=np.exp(-dt/tau);return lfilter([1-a],[1,-a],u,zi=[a*u[0]])[0]
    return np.column_stack([np.ones_like(u),u,m,u*m,u*u,m*m,smooth(.12),smooth(.65),smooth(2.8)])
def sessions():
    ix=[];signals={};tables=[];cal={}
    with zipfile.ZipFile(DATA/'training.zip') as zz:
        names=[n for n in zz.infolist() if n.filename.endswith('.csv') and '/Node_Dataset/' in n.filename]
        seen=set();groups={}
        for n in sorted(names,key=lambda x:x.filename):
            if n.CRC in seen:continue
            seen.add(n.CRC);hw='H100' if '/H100/' in n.filename else 'B200';kind='LLM' if 'Text Generation' in n.filename else 'Diffusion'
            groups.setdefault((hw,kind),[]).append(n)
        for hw in ['H100','B200']:
            db=[]
            for kind in ['Diffusion','LLM']:
                for ixfile,n in enumerate(groups[hw,kind]):
                    split=('test' if ixfile%5==1 else 'validation' if ixfile%5==3 else 'fit')
                    df=pd.read_csv(zz.open(n),usecols=lambda k:k=='timestamp' or bool(re.fullmatch(r'gpu\d+_(power_W|utilization_percent|mem_utilization)',k)))
                    def mean(s):return df.filter(regex=s).mean(axis=1).to_numpy(dtype=float)
                    ts=pd.to_datetime(df.timestamp,format='mixed').astype('int64').to_numpy()/1e9
                    raw=np.column_stack([ts,mean(r'_utilization_percent$')/100,mean('_mem_utilization$')/100,mean('_power_W$')*8/1000])
                    raw=raw[np.isfinite(raw).all(axis=1)];raw=raw[np.r_[True,np.diff(raw[:,0])>0]]
                    dt=np.median(np.diff(raw[:,0])); t=np.arange(0,raw[-1,0]-raw[0,0],dt)
                    obs=np.array([np.interp(t,raw[:,0]-raw[0,0],raw[:,k]) for k in range(1,4)])
                    mat=feature(obs[0],obs[1],dt);db.append((split,n.filename,kind,dt,t,obs,mat,len(df)))
                    ix.append([hw,kind,split,Path(n.filename).name,n.CRC,len(df),dt,float(np.quantile(np.diff(raw[:,0]),.99))])
            a=np.vstack([v[6][::3] for v in db if v[0]=='fit']);y=np.concatenate([v[5][2,::3] for v in db if v[0]=='fit'])
            # Exogenous counters only. No wattage, reported TDP percentage or future sample enters predictors.
            co=np.linalg.solve(a.T@a+np.eye(a.shape[1])*.05,a.T@y);cal[hw]=co
            typ=[];held=[]
            for split,name,kind,dt,t,obs,mat,nraw in db:
                pred=mat@co;truth=obs[2];err=pred-truth
                f,ps=welch(truth,1/dt,nperseg=min(1023,len(t)))
                _,pm=welch(pred,1/dt,nperseg=min(1023,len(t)))
                band=(f>=.1)&(f<=min(10,.45/dt))
                pf=f[band][ps[band].argmax()];ph=f[band][pm[band].argmax()]
                row=[hw,kind,split,Path(name).name,len(t),dt,abs(err).mean(),np.sqrt(np.mean(err**2)),abs(err).max(),abs(err.mean())/truth.mean(),100*np.sqrt(np.mean(err**2))/np.ptp(truth),pf,ph,np.trapz(pm[band],f[band])/max(1e-10,np.trapz(ps[band],f[band]))-1]
                tables.append(row)
                if split=='fit':typ.append([np.quantile(truth,.05),np.quantile(truth,.85)])
                if split=='test':
                    held.append((name,kind,dt,t,truth,pred,obs[0]))
            cal[hw+'_idle_active_kW']=np.median(typ,axis=0)
            for kind in ['Diffusion','LLM']:
                z=next(v for v in held if v[1]==kind)
                name,_,dt,t,y,p,u=z
                n=1023;window=np.array([np.ptp(y[j:j+n]) for j in range(0,len(t)-n,n)])
                i=int(np.argmax(window))*n
                tag=hw+'_'+kind;signals[tag+'_t']=t[i:i+n]-t[i];signals[tag+'_y']=y[i:i+n];signals[tag+'_pred']=p[i:i+n];signals[tag+'_util']=u[i:i+n]
    pd.DataFrame(ix,columns=['hardware','task','split','file','archive_crc32','raw_samples','median_dt_s','p99_dt_s']).to_csv(OUT/'sessions.csv',index=False)
    pd.DataFrame(tables,columns=['hardware','task','split','file','n_uniform','dt','MAE_kW','RMSE_kW','max_abs_kW','energy_rel','NRMSE_pct','peak_meas_Hz','peak_pred_Hz','band_energy_rel']).to_csv(OUT/'mapping.csv',index=False)
    writej('mapping_coefficients.json',cal);np.savez_compressed(OUT/'telemetry.npz',**signals)
def workload():
    with tarfile.open(DATA/'ali_task.tar.gz') as z:
        df=pd.read_csv(z.extractfile(z.getmembers()[0]),header=None,names=['job','role','instances','state','start','end','cpu','mem','gpu','gpu_type'])
    # An actual source day; independent RNG thins the population to the capacity of this design.
    day=24; rng=np.random.default_rng(1129)
    cand=df[(df.state=='Terminated')&(df.gpu>0)&(df.start>=day*86400)&(df.start<(day+1)*86400)].copy()
    cand['steps']=np.ceil((cand.end-cand.start)/300);cand['release']=((cand.start-day*86400)//300).astype(int)
    cand['nodes']=np.ceil(cand.instances*cand.gpu/800).clip(1,8)
    cand=cand[(cand.steps>=2)&(cand.steps<=24)&(cand.release+cand.steps<=NT)]
    order=rng.permutation(len(cand));occupied=np.zeros(NT);rows=[]
    for k in order:
        r=cand.iloc[k];s=int(r.release);d=int(r.steps);n=int(r.nodes)
        # Research cohort mapping: replicate identical job instances in batches of 3 servers.
        n=min(8,max(3,3*n))
        if np.max(occupied[s:s+d])+n>37:continue
        occupied[s:s+d]+=n
        rows.append([r.job,r.role,s,d,n,int(rng.integers(0,3)),int(rng.choice([0,3,6,12])),int(rng.integers(2,5))])
        if len(rows)>=390:break
    jobs=pd.DataFrame(rows,columns=['job','role','release','duration','nodes','home','slack','checkpoint'])
    jobs.sort_values(['release','job']).to_csv(OUT/'jobs.csv',index=False)
    # The 2023 trace is roughly one hour. Replay alternating complete conversation/code sessions
    # with their original inter-arrival times, with an explicitly designed daily request multiplicity.
    az=[]
    for name in ['conv','code']:
        d=pd.read_csv(DATA/('azure_'+name+'.csv'))
        t=pd.to_datetime(d.TIMESTAMP,format='mixed').astype('int64').to_numpy()/1e9;t-=t[0]
        az.append((t,d.ContextTokens.to_numpy(),d.GeneratedTokens.to_numpy()))
    loads=[];requests=[]
    for hour in range(24):
        ts,ct,gt=az[hour%2];slots=np.minimum(11,(ts//300).astype(int))
        counts=np.bincount(slots,minlength=12); val=np.bincount(slots,weights=ct*.18+gt,minlength=12)/300
        loads.extend(val*(1+.30*np.sin(2*np.pi*(hour-8)/24)));requests.extend(counts)
    price=pd.read_csv(DATA/'caiso.zip');price=price[price.LMP_TYPE=='LMP'].sort_values('INTERVALSTARTTIME_GMT')
    assert len(price)==24
    y=np.asarray(loads); inf=np.clip(np.ceil(2+7*y/np.quantile(y,.9)),2,13).astype(int)
    t=np.arange(NT)/12
    # The admission mix is synthetic; individual request lengths and inter-arrival times retain source timing.
    shares=np.stack([.39+.1*np.cos(t/4),.35-.065*np.sin(t/3),.26-.1*np.cos(t/4)+.065*np.sin(t/3)],axis=1)
    alloc=np.floor(inf[:,None]*shares).astype(int)
    for k in range(NT):
        for i in np.argsort(-(inf[k]*shares[k]-alloc[k]))[:inf[k]-alloc[k].sum()]:alloc[k,i]+=1
    np.savez_compressed(OUT/'day_input.npz',hour=t,price=np.repeat(price.MW.to_numpy(),12),inference=alloc,tokens=y,requests=requests)
if __name__=='__main__':sessions();workload()
