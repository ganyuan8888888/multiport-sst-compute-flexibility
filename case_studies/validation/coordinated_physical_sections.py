"""Recompute the thermal cycle ownership and fault workload channels of the admitted schedule."""
import numpy as np
import pandas as pd
from inputs import OUT
from thermal_event_history import mission
from service_domain_projection import attributed_work
from recovery import kernel,snapshot
from threadpoolctl import threadpool_limits

def run():
    method="M4ramp14"
    mission((method,),"coordinated_")
    names=pd.read_csv(OUT/"postfault_work_attribution.csv",nrows=0).columns
    pd.DataFrame(attributed_work(method,"M4"),columns=names).to_csv(OUT/"coordinated_work_attribution.csv",index=False)
    d=np.load(OUT/f"day_{method}.npz");inf=np.load(OUT/"day_input.npz")["inference"];rows=[]
    for t in range(288):
        for p in range(3):
            for offset in (-5.,-2.5,0.,2.5,5.):
                c,e,h,debt=snapshot(p,d["seats"][t],d["energy"][t],d["Tj"][t,1:]+offset,d["pending"][t,p],inf[t])
                rows.append((method,t,p+1,offset,c,e,h,debt,max(-1,kernel(c)[0,e,h,0]),d["load"][t,p]))
    names=pd.read_csv(OUT/"daily_recovery_samples.csv",nrows=0).columns
    pd.DataFrame(rows,columns=names).to_csv(OUT/"coordinated_daily_recovery_samples.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(1):run()
