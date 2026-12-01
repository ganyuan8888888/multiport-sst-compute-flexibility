"""Time-resolved active-power sections of the same P–Q feasibility search as R8."""
from pq_case_inputs import scheduled_day, POLICY, result as pq_file, reactive_commands
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from pq_service_sections import (OUT, SLOT, HOLD, STEPS, GRID, HISTORY_BUDGET, LAYER_BUDGET,
    TEMPS, BUDGETS, MissionWaves, TaskSpectrum, ActionSweep, PCCPlane, Projection, history, front_history)


def sections(slot):
    day=scheduled_day()
    signal,_=MissionWaves(POLICY).slot(slot)
    study=TaskSpectrum(signal[:int(HOLD/.02)])
    action=ActionSweep(day,81,study,slot)
    # A separate grid command is read at each time. During a single comparison
    # all conditions receive exactly the same command as well as the same jobs.
    q=reactive_commands().loc[slot]
    plane=PCCPlane(day,2.5,5.,slot,[q],(-1250.,1250.))
    magnetic=history(day,slot)
    src=front_history(day,slot)
    site=action.thermal(magnetic,None)[0][0,len(action.u)//2]
    amps=np.linspace(0.,120.,1201)
    front_loss=src.replay(amps,STEPS)[2]
    loss=np.interp(plane.current[0],amps,front_loss)
    schedule=brentq(lambda p:p-site-np.interp(p,plane.p,loss),-1250.,1250.)
    decision=Projection(plane,action,magnetic,src)
    names=[];masks=[]
    def include(name,flag):
        names.append(name);masks.append(flag[0])
    for initial in (None,*TEMPS):
        z=decision.at(initial)
        if initial is None:
            include("Service",plane.rating&z["control"])
            include("Static",z["static"])
            include("Dynamic",z["dynamic"])
            include("Electrothermal",z["damage"]<=LAYER_BUDGET)
            for b in BUDGETS:include(f"Budget {b:g}",z["damage"]<=b)
        else:
            include(f"Initial {initial:g}",z["damage"]<=HISTORY_BUDGET)
    return slot,schedule,q,plane.p,names,masks


def run():
    with ProcessPoolExecutor(4) as pool:
        output=list(pool.map(sections,range(0,288,6),chunksize=2))
    slot,nom,q,p,names,masks=zip(*output)
    if not all(np.array_equal(p[0],x) for x in p) or not all(x==names[0] for x in names):
        raise ArithmeticError("Daily slices have different axes or physical conditions")
    mask=np.array(masks)
    rows=[]
    for j,t in enumerate(slot):
        for k,key in enumerate(names[0]):
            good=np.flatnonzero(mask[j,k])
            pieces=np.split(good,np.flatnonzero(np.diff(good)>1)+1) if len(good) else []
            if not pieces:
                rows.append((t,t/12.,q[j],nom[j],key,0,0,np.nan,np.nan))
            for piece,ix in enumerate(pieces,1):
                rows.append((t,t/12.,q[j],nom[j],key,piece,len(pieces),p[0][ix[0]],p[0][ix[-1]]))
    pd.DataFrame(rows,columns=["slot","hour","fixed_Q_kvar","base_PCC_kW","condition","piece","count","p_low","p_high"]).to_csv(pq_file("pq_daily_checked_intervals.csv"),index=False)
    np.savez_compressed(pq_file("pq_daily_conditioned_sections.npz"),slots=slot,p=p[0],q=q,schedule=nom,
                        names=names[0],masks=mask)
    # Inspect the 14:00 line against the independent 321-knot 2-D search.
    # Only compare where its adjacent two Q grid nodes share the same decision.
    high=np.load(pq_file("pq_search_2.5kW.npz"))
    i=list(slot).index(SLOT);top=np.searchsorted(high["q"],q[i])
    overlap=np.searchsorted(p[0],high["p"])
    checks=[]
    for j,key in enumerate(names[0]):
        a=list(high["names"]).index(key)
        lower,upper=high["masks"][a,top-1:top+1]
        common=lower==upper
        discrepancy=common & (mask[i,j,overlap]!=lower)
        checks.append((key,common.sum(),discrepancy.sum()))
        if discrepancy.sum()>2:raise ArithmeticError("Daily and full-plane searches disagree on a matched section")
    pd.DataFrame(checks,columns=["condition","comparable_points","different_decisions"]).to_csv(pq_file("pq_daily_plane_crosscheck.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
