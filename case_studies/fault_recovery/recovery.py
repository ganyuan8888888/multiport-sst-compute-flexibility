"""Finite recovery game. All controls precede uncertainty; quanta have named physical units.
The safe-set ordinate is maximum checkpointed service debt, in eight-GPU server slots.
For a fixed action the transitions are monotone in debt. This permits exact scalar
backward recursion on integer battery, cooling, and in-flight migration states.
"""
import itertools
from functools import lru_cache
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(**kwargs):return lambda f:f
H=6; EMAX=12; HOTMAX=4
# One energy quantum is 1.5 kWh across surviving branches above emergency floor.
# Start 1 batch (4 servers) of migration per slot, available after one pipeline delay.
# A cooled survivor supplies 'cap - hot' base service batches; battery burst adds 2.
@njit(cache=True)
def actions(e,hot,pipe,cap,stress):
    vals=[]
    for burst in range(3):
        for launch in range(2):
            cooling=1 if burst==0 else 0
            if burst+launch>e or hot+burst-cooling>HOTMAX:continue
            delivered=max(0,cap-hot//2-stress)+2*burst+2*pipe
            vals.append((burst,launch,delivered,e-burst-launch,max(0,hot+burst-cooling),launch))
    return vals
@njit(cache=True)
def backward(cap,Hh,arrival=2):
    out=np.zeros((Hh+1,EMAX+1,HOTMAX+1,2),np.int64)
    out[Hh,:,:,:]=0
    for k in range(Hh-1,-1,-1):
        for e in range(EMAX+1):
            for hot in range(HOTMAX+1):
                for pipe in range(2):
                    best=-100000
                    for burst,launch,serve,en,hn,pn in actions(e,hot,pipe,cap,0):
                        if out[k+1,en,hn,pn]<0 or out[k+1,en,min(HOTMAX,hn+1),pn]<0:continue
                        a=serve+out[k+1,en,hn,pn]-arrival
                        b=max(0,serve-1)+out[k+1,en,min(HOTMAX,hn+1),pn]-(arrival+1)
                        best=max(best,min(a,b))
                    out[k,e,hot,pipe]=best
    return out
@lru_cache(maxsize=96)
def kernel(cap,h=H):return backward(int(cap),int(h))
def policy_action(table,k,e,hot,pipe,cap,work):
    best=None
    for burst,launch,serve,en,hn,pn in actions(e,hot,pipe,cap,0):
        remaining = (table[k+1,en,hn,pn], table[k+1,en,min(HOTMAX,hn+1),pn])
        margins = [serve + remaining[0] - 2, max(0, serve - 1) + remaining[1] - 3]
        if min(remaining) < 0:
            margins = [-100000, -100000]
        score=(min(margins),-abs(work+2-serve) if k==len(table)-2 else -burst-launch)
        if best is None or score>best[0]:best=(score,(burst,launch))
    return best[1]
def replay(cap,e,hot,debt,w,table=None,controller=None):
    # Forward replay evolves explicit arrivals/service and one-stage migration independently.
    e0=e;pipe=0;trace=[(debt,e,hot,0,0,0)];target=debt
    tab=kernel(cap,len(w)) if table is None else table
    for k,shock in enumerate(w):
        if controller is None:
            b,m=policy_action(tab,k,e,hot,pipe,cap,debt)
        else:
            b,m=controller(k,e,hot,pipe,debt,trace)
        serve=max(0,cap-hot//2)+2*b+2*pipe-int(shock)
        incoming=2+int(shock);take=min(debt+incoming,max(0,serve));debt+=incoming-take
        e-=b+m;hot=min(HOTMAX,max(0,hot+b-int(b==0))+int(shock))
        pipe=m;trace.append((debt,e,hot,take,b,m))
    return np.asarray(trace)
def brute(cap,e,hot,pipe,debt,steps):
    """Independent exhaustive AND/OR oracle for small instances. No backward table calls."""
    @lru_cache(None)
    def rec(e,h,p,q,left):
        if not left:return q<=0
        for u in range(3):
            for l in (0,1):
                if u+l>e or h+u-int(u==0)>4:continue
                ok=True
                for w in (0,1):
                    sn=max(0,cap-h//2)+2*u+2*p-w
                    after=max(0,q+2+w-max(0,sn))
                    if not rec(e-u-l,min(4,max(0,h+u-int(u==0))+w),l,after,left-1):ok=False;break
                if ok:return True
        return False
    return rec(e,hot,pipe,debt,steps)
def snapshot(port,nodes,energy,temperature,checkpoint_loss=None,inference=None):
    good=np.arange(3)!=port
    # Base capacity: seats that remain after serving healthy incumbents.
    cap=int(np.clip(np.floor((48-np.sum(nodes[good]))/2),0,10))
    e=int(np.clip(np.floor(np.sum(np.maximum(energy[good]-36,0))/1.5),0,EMAX))
    hot=int(np.clip(np.floor((np.max(temperature[good])-40)/5),0,HOTMAX))
    rollback=0 if checkpoint_loss is None else int(checkpoint_loss)
    inf=0 if inference is None else inference[port]
    debt=int(np.ceil(inf+.25*(nodes[port]-inf+rollback)))
    return cap,e,hot,debt
