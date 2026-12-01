"""Resolve discrete scheduled configurations into observed per-task fast power templates."""
import hashlib,zipfile
import numpy as np,pandas as pd
from scipy.signal import windows
from scipy.ndimage import gaussian_filter1d
from electrical import BusModel,VDC,exact_cycle,jac,KP,KI
from inputs import DATA,OUT
def templates():
    from pathlib import Path
    store=OUT/'templates_fast.npz'
    if store.exists():return np.load(store)
    meta=pd.read_csv(OUT/'sessions.csv');u={}
    with zipfile.ZipFile(DATA/'training.zip') as z:
        src={x.CRC:x for x in z.infolist()}
        for name,r in meta[meta.split=='test'].groupby('hardware'):
            for j,line in enumerate(r.itertuples()):
                df=pd.read_csv(z.open(src[line.archive_crc32]),usecols=lambda c:c=='timestamp' or c.startswith('gpu') and c.endswith('_power_W'))
                t=pd.to_datetime(df.timestamp,format='mixed').astype('int64').to_numpy()/1e9;t-=t[0]
                p=df.filter(like='_power_W').sum(axis=1,min_count=8).to_numpy();ix=np.isfinite(p)
                new=np.arange(0,t[ix][-1],.02);u[name+str(j)]=np.interp(new,t[ix],p[ix])/1000
    np.savez_compressed(store,**u);return np.load(store)
def mission(method):
    db=templates();data={k:db[k] for k in db.files}
    d=np.load(OUT/('day_'+method+'.npz'));plan=np.load(OUT/('assign_'+method+'.npz'))['plan'];jobs=pd.read_csv(OUT/'jobs.csv')
    active=[[] for _ in range(288)]
    for (j,p,s),a in zip(plan,jobs.itertuples()):
        seed=int.from_bytes(hashlib.sha256((a.job+str(j)).encode()).digest()[:4],'little')
        for age in range(a.duration):active[s+age].append((p,age,a.nodes,seed,a.checkpoint))
    for slot in range(288):
        n=1023;offsets=np.arange(n);wave=np.zeros((3,n))
        for p,age,nodes,seed,k in active[slot]:
            hw=['H100','B200','H100'][p];buf=data[hw+str(seed%4)]
            start=(seed//11+age*15000)%(len(buf)-n-130)
            scale=.65 if (age+1)%k==0 else .72 if age==0 else 1.
            for node in range(nodes):
                stagger=(seed//113+node*7)%29
                piece=buf[start+stagger+offsets]
                wave[p]+=scale*(piece-piece.mean())/.955
        yield d,slot,wave
def sweep_spectrum():
    n=1023;dt=.02;f=np.fft.rfftfreq(n,dt)[1:];sel=f<=12;fr=f[sel]
    bands=np.arange(.25,11.01,.125);window=windows.hann(n,sym=False)
    w=np.exp(-.5*((bands[:,None]-fr)/.30)**2)
    out=[];winding=[];spect=[];observed=[];mode=[]
    for d,s,signal in mission('M4'):
        m=BusModel(d['load'][s]*1000,d['battery'][s]*1000)
        inp=np.fft.rfft(signal*1000*window,axis=1)[:,1:][:,sel]/window.sum()
        lam,v=np.linalg.eig(m.A);ivb=np.linalg.solve(v,m.B[:,:3])
        H=np.einsum('ik,kf,kj->fij',v[:3],1/(2j*np.pi*fr[None,:]-lam[:,None]),ivb)
        spec=np.einsum('fij,jf->if',H,inp)
        # Normalized finite-window cross-channel reconstruction includes coherent phases.
        level=np.sqrt(w@(2*abs(spec[1])**2/1.5))*1000
        pv=jac(lambda v:exact_cycle(np.r_[0.,m.phi]/(2*np.pi),np.r_[VDC,v])[1][2:3],m.v)[0]
        pp=jac(lambda ph:exact_cycle(np.r_[0.,ph]/(2*np.pi),np.r_[VDC,m.v])[1][2:3],m.phi)[0]
        coeff=pv[None,:]-pp[None,:]*(KP[None,:]+KI[None,:]/(2j*np.pi*fr[:,None]))
        envelope=np.sum(coeff*spec.T,axis=1)
        winding.append(1000*np.sqrt(w@(2*abs(envelope)**2/1.5)))
        out.append(level);spect.append(np.sum(abs(spec)**2,axis=0));observed.append(signal.std(axis=1));mode.append(m.alpha)
    np.savez_compressed(OUT/'day_voltage_spectral_surface.npz',hour=np.arange(288)/12,freq=bands,mV=np.asarray(out).T,winding_mA=np.asarray(winding).T,spectrum=spect,std_kW=observed,alpha=mode)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):sweep_spectrum()
