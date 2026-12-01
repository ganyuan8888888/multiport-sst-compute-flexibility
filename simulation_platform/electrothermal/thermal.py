"""Continuous Foster response, shared cooling and online turning-point ledger."""
import numpy as np
from scipy.linalg import expm
from electrical import device
RTH=np.array([.031,.059,.087]);TAU=np.array([.052,.63,7.6])
RSINK=.045;TSINK=180.
def relative_range(d,m):
    return (d/20)**4*np.exp(-.35/8.617333262e-5*(1/(m+273.15)-1/333.15))
def rainflow(trace):
    """ASTM-style stack including residue half-cycles; a prefix is never double-counted."""
    y=np.asarray(trace);y=y[np.r_[True,np.diff(y)!=0]]
    if len(y)<2:return np.empty((0,3))
    ex=y[np.r_[True,np.diff(y)[:-1]*np.diff(y)[1:]<0,True]]
    stack=[];cycles=[]
    for v in ex:
        stack.append(v)
        while len(stack)>=3:
            a,b,c=stack[-3:]
            if abs(c-b)<abs(b-a):break
            if len(stack)==3:
                cycles.append((abs(b-a),(a+b)/2,.5));stack.pop(0)
            else:
                cycles.append((abs(b-a),(a+b)/2,1.));stack[-3:]=[c]
    cycles += [(abs(b-a),(a+b)/2,.5) for a,b in zip(stack,stack[1:])]
    return np.asarray(cycles).reshape(-1,3)
def mission(rms,ambient=38.,dt=300.,initial=0.):
    rms=np.asarray(rms);theta=np.full((rms.shape[1],3),initial/3);sink=0.
    ea=np.exp(-dt/TAU);eb=np.exp(-dt/TSINK);tj=np.ones(rms.shape[1])*(ambient+initial)
    temps=[];losses=[];sinks=[]
    for rr in rms:
        for _ in range(18):
            los=device(rr,tj);hot=ea*theta+(1-ea)*los[:,None]*RTH
            sk=eb*sink+(1-eb)*RSINK*np.sum(los)*4
            new=ambient+hot.sum(axis=1)+sk
            if np.max(abs(tj-new))<1e-9:break
            tj=new
        theta=hot;sink=sk;tj=new;temps.append(tj);losses.append(los);sinks.append(sink)
    temps=np.array(temps);cycles=[rainflow(np.r_[ambient+initial,temps[:,p]]) for p in range(temps.shape[1])]
    damage=np.array([sum(relative_range(c[:,0],c[:,1])*c[:,2]) if len(c) else 0 for c in cycles])
    return temps,np.asarray(losses),damage,np.asarray(sinks),cycles
