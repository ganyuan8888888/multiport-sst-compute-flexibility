"""Check Jian et al. (2024), Eqs. (3)–(12), on the Table V–VI native CPU equipment."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp
from inputs import OUT

# Native units and two homogeneous pools per IDC, IEEE TSG 15(1), p.348.
FREQ=np.array([[.8,1.5,2.,2.7,3.],[1.,1.5,2.2,2.9,3.4]])
COUNT=np.array([2400,1800]);FIX=np.array([.053,.068]);C2=np.array([.0013,.0011]);C1=5.;PUE=1.2

def frequency_trial(fraction):
    caps=.9*C1*COUNT[:,None]*FREQ
    request=fraction*caps[:,-1].sum()
    c=PUE*C2[:,None]*FREQ**2
    fixed=PUE*(COUNT@FIX)
    # Exact disjunctive reformulation with per-setting work assigned only to enabled clocks.
    select=np.zeros((2,20));select[0,:5]=1;select[1,5:10]=1
    work=np.r_[np.zeros(10),np.ones(10)]
    a=np.vstack([select,work,np.c_[-np.diag(caps.ravel()),np.eye(10)]])
    limits=LinearConstraint(a,np.r_[1.,1.,request,np.full(10,-np.inf)],np.r_[1.,1.,request,np.zeros(10)])
    ans=milp(np.r_[np.zeros(10),c.ravel()],integrality=np.r_[np.ones(10),np.zeros(10)],
       bounds=Bounds(np.zeros(20),np.r_[np.ones(10),caps.ravel()]),constraints=limits,options={"mip_rel_gap":1e-9})
    if not ans.success:raise ArithmeticError(ans.message)
    idx=np.argmax(ans.x[:10].reshape(2,5),axis=1);load=ans.x[10:].reshape(2,5).sum(1)
    alternatives={}
    for chosen in product(range(5),repeat=2):
        q=np.array(chosen);k=np.arange(2);marginal=c[k,q];available=caps[k,q]
        if request>sum(available)+1e-8:continue
        i,j=np.argsort(marginal);s=min(request,available[i])
        alternatives[chosen]=fixed+s*marginal[i]+(request-s)*marginal[j]
    chosen_cost=fixed+ans.fun
    if abs(min(alternatives.values())-chosen_cost)>1e-5 or abs(load.sum()-request)>.0001:
        raise ArithmeticError("Source model enumeration mismatch")
    return (fraction,request,FREQ[0,idx[0]],FREQ[1,idx[1]],*load,chosen_cost,alternatives[4,4],len(alternatives))
def run():
    rows=[frequency_trial(x) for x in np.arange(1,11)/10.]
    pd.DataFrame(rows,columns="load_fraction request_per_s clock_I_GHz clock_II_GHz work_I_per_s work_II_per_s optimized_kW max_clock_kW feasible_clock_pairs".split()).to_csv(OUT/"M2_source_CPU_replay.csv",index=False)
if __name__=="__main__":run()
