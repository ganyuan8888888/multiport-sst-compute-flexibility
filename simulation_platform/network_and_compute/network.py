"""Radial complex-power AC sweep; cross-check using the independent OpenDSS solver."""
import re, os
from functools import lru_cache
import numpy as np,pandas as pd
from inputs import DATA,OUT
def case33():
    text=(DATA/'case33bw.m').read_text()
    def block(name):
        s=re.search(r'mpc\.'+name+r'\s*=\s*\[(.*?)\];',text,re.S)[1]
        return np.array([[float(x) for x in row.split('%')[0].replace(';','').split()] for row in s.splitlines() if row.split('%')[0].strip()])
    bus=block('bus');br=block('branch');br=br[br[:,10]==1]
    return bus,br
def sweep(mult,p,q,node=6,vsub=1.04,*,q_mult=None):
    bus,br=case33_cached; parent=br[:,0].astype(int)-1;child=br[:,1].astype(int)-1
    z=(br[:,2]+1j*br[:,3])/(12.66**2/10);p=np.atleast_1d(p);q=np.broadcast_to(q,p.shape)
    mult=np.broadcast_to(mult,p.shape)
    reactive_mult=mult if q_mult is None else np.broadcast_to(q_mult,p.shape)
    S=(bus[None,:,2]*mult[:,None]+1j*bus[None,:,3]*reactive_mult[:,None])/10000
    S[:,node-1]+=(p-1j*q)/10000 # V in p.u.; Q positive support
    v=np.ones(S.shape,complex)*vsub
    for j in range(60):
        cur=np.conj(S/v);old=v.copy()
        for a,b in zip(parent[::-1],child[::-1]):cur[:,a]+=cur[:,b]
        for a,b,zz in zip(parent,child,z):v[:,b]=v[:,a]-zz*cur[:,b]
        if np.max(abs(v-old))<1e-11:break
    return abs(v),abs(cur[:,child])*10000/(np.sqrt(3)*12.66),j+1
case33_cached=case33()
@lru_cache(maxsize=1)
def _background_profile(sources):
    column='total_site_electricity_kw'
    single=sum(pd.read_parquet(path,columns=[column],use_threads=False)[column].iloc[120*96:121*96].to_numpy(copy=True)
               for path,_,_ in sources)
    return np.interp(np.arange(288)/3,np.arange(96),.48+.47*(single-single.min())/max(np.ptp(single),1e-8))


def background():
    files=sorted(DATA.glob('com_*.parquet'))
    sources=tuple((f,f.stat().st_size,f.stat().st_mtime_ns) for f in files)
    return _background_profile(sources).copy()
def select_node():
    rows=[]
    for node in [3,6,12,18,25,30]:
        v,i,_=sweep(np.array([.95]),np.array([830.]),0,node)
        rows.append((node,v.min(),i.max()))
    # Farthest in candidate list by path impedance among those meeting the design voltage at admission.
    bus,br=case33_cached;length={1:0.}
    for r in br:length[int(r[1])]=length[int(r[0])]+np.hypot(r[2],r[3])
    viable=[r for r in rows if r[1]>=.95 and r[2]<=300]
    return max(viable,key=lambda r:length[r[0]])[0],np.array(rows)
def smart_run(p,q,mults):
    import opendssdirect as dss
    cwd=os.getcwd()
    try:
        dss.Text.Command('compile ['+str(DATA/'smart'/'Master.dss')+']');dss.Solution.Solve()
        buses=dss.Circuit.AllBusNames()
        candidates=[]
        for b in buses:
            dss.Circuit.SetActiveBus(b)
            if dss.Bus.kVBase()>7 and all(i in dss.Bus.Nodes() for i in [1,2,3]):candidates.append(b)
        bus=candidates[len(candidates)//2]
        dss.Circuit.SetActiveBus(bus);kv=dss.Bus.kVBase()*np.sqrt(3)
        dss.Text.Command(f'new Load.AI phases=3 bus1={bus}.1.2.3 conn=wye kv={kv} model=1 kw=400 kvar=0')
        vals=[]
        for pp,qq,k in zip(p,q,mults):
            dss.Solution.LoadMult(float(k))
            dss.Text.Command(f'edit Load.AI kw={pp/k} kvar={-qq/k}');dss.Solution.Solve()
            if not dss.Solution.Converged():raise RuntimeError('OpenDSS did not converge')
            vs=np.array(dss.Circuit.AllBusMagPu());live=vs[vs>.1]
            dss.Circuit.SetActiveBus(bus);pr=np.array(dss.Bus.puVmagAngle())[::2]
            vals.append([live.min(),live.max(),*pr[:3],dss.Circuit.Losses()[0]/1000])
        return np.asarray(vals),bus,len(buses)
    finally:os.chdir(cwd)
