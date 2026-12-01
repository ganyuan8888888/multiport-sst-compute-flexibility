"""Resolve the Q headroom at the most changed active-power slice and its adjacent grid points."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pq_dispatch_missions import inputs,adjusted,classify,TARGET
from pq_service_sections import ActionSweep,PCCPlane,Projection,history,front_history,OUT

def run():
    initial=pd.read_csv(OUT/"matched_p_reactive_support.csv").pivot(index="P_kW",columns="action",values="maximum_kvar")
    diff=(initial["Released jobs"]-initial["Standing jobs"]).dropna()
    pstar=float(diff.idxmax())
    day,scope,waves,inference,_=inputs();mem=history(day,TARGET);front=front_history(day,TARGET)
    # Use a uniform fine Q grid; extend the P mesh outward to evaluate both transient extremes.
    # ActionSweep separately inverts power at each tested P, allowing all seven store groups.
    q=np.arange(600.,1251.,1.25)
    plane=PCCPlane(day,1.25,1.25,TARGET,q,(0.,125.))
    pts=(plane.p>=pstar-5.)&(plane.p<=pstar+5.)
    rows=[]
    for n in (161,321):
        masks=np.zeros((3,len(q),pts.sum()),bool)
        for i,act in enumerate(scope.action_set(TARGET)):
            target,seats,wave=adjusted(day,scope,waves,act,TARGET)
            actions=ActionSweep(target,n,wave,TARGET);pr=Projection(plane,actions,mem,front)
            result=pr.at(None)["temp"][:,pts]
            if not i:masks[0]=result
            masks[1]|=result
            flags=classify(actions,seats,day,TARGET,inference,mem)[0]
            masks[2]|=(result if np.all(flags) else pr.at(None,flags)["temp"][:,pts])
        for i,p in enumerate(plane.p[pts]):
            for j,name in enumerate(("Standing jobs","Released jobs","30 min")):
                found=q[masks[j,:,i]]
                rows.append((n,p,name,p==pstar,max(found) if len(found) else np.nan,1.25,q.min()))
    df=pd.DataFrame(rows,columns="knots P_kW action primary maximum_kvar Q_spacing_kvar search_floor_kvar".split())
    df.to_csv(OUT/"refined_reactive_fibre.csv",index=False)
    print(df[df.primary].to_string(index=False),flush=True)
if __name__=="__main__":
    with threadpool_limits(1):run()
