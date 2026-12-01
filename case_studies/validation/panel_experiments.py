"""Independent experiments for high-density panels. Inputs and plotted ordinates are exported."""
import numpy as np,pandas as pd,zipfile
from pathlib import Path
from scipy.integrate import solve_ivp
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d
from electrical import *
from inputs import DATA,OUT
def response():
    daily=np.load(OUT/'day_M4.npz');slot=int(np.argmax(daily['seats'].sum(axis=1)))
    p=daily['load'][slot]*1000;b=daily['battery'][slot]*1000;m=BusModel(p,b)
    t=np.linspace(0,.45,501);pulse=p*np.array([.34,.45,.23])
    def ramp(x):u=np.clip(x,0.,1.);return u*u*(3-2*u)
    def load(t):return p-pulse*ramp((t-.025)/.09)*(1-ramp((t-.175)/.12))
    fsets=np.array([4.,6.,8.,11.,15.,21.,30.])
    current=[];bus=[];margins=[]
    for f in fsets:
        om=2*np.pi*f;d=np.diag(m.J);kp=2*.77*C*om/d;ki=C*om**2/d
        ict=1/C
        A=m.A.copy();A[:3,:3]=ict[:,None]*(m.G-m.J@np.diag(kp));A[:3,3:6]=ict[:,None]*(m.J@np.diag(ki))
        margins.append(-np.linalg.eigvals(A).real.max())
        def ode(t,x):
            v,z,il,ib=np.split(x,4);err=VDC-v;cmd=m.phi+kp*err+ki*z; ph=np.clip(cmd,-.85,.85)
            return np.r_[(bridge_current(ph,v)-il+ib)/C,err+(ph-cmd)/kp,(load(t)/v-il)/TAUL,(b/v-ib)/TAUS]
        sol=solve_ivp(ode,(0,t[-1]),m.x,t_eval=t,method='DOP853',rtol=9e-9,atol=1e-9,max_step=.001)
        assert sol.success
        peak=[]
        for x in sol.y.T:
            v,z=x[:3],x[3:6];ph=np.clip(m.phi+kp*(800-v)+ki*z,-.85,.85)
            peak.append(exact_cycle(np.r_[0.,ph]/(2*np.pi),np.r_[800.,v])[1][0])
        current.append(peak);bus.append(sol.y[:3])
    np.savez_compressed(OUT/'bandwidth_test.npz',time=t,bandwidth=fsets,current=current,v=bus,alpha=margins,slot=slot,power=np.array([load(k) for k in t]))
def raw_sessions():
    meta=pd.read_csv(OUT/'sessions.csv')
    inp=[]
    with zipfile.ZipFile(DATA/'training.zip') as z:
        by_crc={k.CRC:k for k in z.infolist()}
        for hw,kind in [('H100','LLM'),('B200','LLM'),('H100','Diffusion')]:
            s=meta[(meta.hardware==hw)&(meta.task==kind)&(meta.split=='test')].iloc[0]
            a=pd.read_csv(z.open(by_crc[s.archive_crc32]),usecols=lambda c:c=='timestamp' or c.endswith('_power_W') and c.startswith('gpu'))
            tt=pd.to_datetime(a.timestamp,format='mixed').astype('int64').to_numpy()/1e9;tt-=tt[0]
            power=a.filter(like='_power_W').sum(axis=1,min_count=8).to_numpy();valid=np.isfinite(power)
            inp.append((tt[valid],power[valid],s.file))
    return inp
def spectrum():
    raw=raw_sessions();dt=.02
    stop=min(420,min(a[0][-1] for a in raw));tt=np.arange(0,stop,dt)
    # Design embedding of three independent recordings; the first 400 s is used regardless of peaks.
    r=np.array([np.interp(tt,t,y)*n/.955 for (t,y,_),n in zip(raw,(12,9,12))])
    S=[]
    for x in r:
        f,t,z=stft(x,fs=1/dt,nperseg=255,noverlap=240,window='hann',boundary=None,padded=False,detrend='constant')
        S.append(z)
    S=np.asarray(S);fsel=(f>=.19)&(f<=10.);fr=f[fsel];S=S[:,fsel];m=BusModel([165e3,197e3,156e3])
    power=np.zeros((len(fr),len(t)))
    for i,hz in enumerate(fr):
        G,_=stress_matrix(m,hz)
        rr=G[2::4,:3]@S[:,i,:]/np.sqrt(.008*CELLS)
        power[i]=2*np.sum(abs(rr)**2,axis=0)
    df=fr[1]-fr[0];centres=np.arange(.4,8.01,.12)
    # Gaussian bandpass intensity; Hann equivalent noise bandwidth is 1.5 DFT bins.
    weights=np.exp(-.5*((centres[:,None]-fr[None,:])/.34)**2)
    z=np.sqrt(np.maximum(0,weights@power/1.5))
    # Mean square energy over a 7.5 second local averaging interval (25 successive STFT frames).
    from scipy.ndimage import uniform_filter1d
    z=np.sqrt(uniform_filter1d(z*z,25,axis=1,mode='nearest'))
    np.savez_compressed(OUT/'mission_spectrum.npz',time=t[::5],freq=centres,rms=z[:,::5],files=[s[2] for s in raw],dt=dt,hop_s=.30)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):response();spectrum()
