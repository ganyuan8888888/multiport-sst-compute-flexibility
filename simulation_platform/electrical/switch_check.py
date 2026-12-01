"""Resistive event-exact magnetic reference, independent of Simscape's fixed-step DAE solver."""
import numpy as np
from scipy.linalg import expm
from electrical import FS,VDC,L,B,R_WIND,flow_phi,exact_cycle,pattern
from inputs import OUT
def reference(t):
    gate=np.loadtxt(OUT/'simscape_gates.csv',delimiter=','); i0=np.loadtxt(OUT/'simscape_initial.csv',delimiter=',')
    t=np.asarray(t);M=-B@np.diag(R_WIND)
    vals=np.zeros((len(t),4));knots=gate[:,0]
    for k in range(len(knots)-1):
        left,right=knots[k:k+2];take=(t>=left-1e-15)&(t<right-1e-15)
        # Spectral solution of the four-dimensional L/R differential equation on this interval.
        lam,vec=np.linalg.eig(M);inv=np.linalg.inv(vec)
        steady=np.linalg.solve(np.diag(R_WIND),gate[k,1:]*VDC);coeff=inv@(i0-steady)
        delta=t[take]-left
        vals[take]=(np.exp(delta[:,None]*lam)*coeff)@vec.T+steady
        i0=vec@(np.exp((right-left)*lam)*coeff)+steady
    vals[t>=knots[-1]-1e-15]=i0
    return vals
def verify_switch():
    out=[]
    for ns in [100,50,25]:
        d=np.loadtxt(OUT/f'simscape_{ns:03d}ns.csv',delimiter=',');pred=reference(d[:,0]);e=d[:,1:]-pred
        mean=np.sqrt(np.mean(e**2,axis=0));maximum=np.max(abs(e),axis=0)
        for p in range(4):out.append([ns,p+1,mean[p],maximum[p],np.sqrt(np.mean(pred[:,p]**2))])
    import pandas as pd
    df=pd.DataFrame(out,columns=['step_ns','winding','rmse_A','maximum_A','event_rms_A']);df.to_csv(OUT/'magnetic_convergence.csv',index=False);return df
if __name__=='__main__':print(verify_switch().to_string(index=False))
