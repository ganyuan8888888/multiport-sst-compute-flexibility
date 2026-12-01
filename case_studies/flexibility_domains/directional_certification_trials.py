"""Directional Taylor residuals and independently ordered finite-scenario separation traces."""
from itertools import product
import numpy as np
import pandas as pd
from electrical import B,VDC,FS,CELLS,terminal
from sampled_ports import port_derivatives
from case_partition_trials import FiniteRackSeparation
from inputs import OUT

def phases(tag="M4",prefix=""):
    stats=pd.read_csv(OUT/(prefix+"taylor_enclosure_trials.csv"))
    phase=np.load(OUT/f"day_{tag}.npz")["phase"][168]
    weights=abs(CELLS*B*VDC**2/(2*np.pi*FS));np.fill_diagonal(weights,0.)
    curr,jac,_=port_derivatives(phase[1:],np.full(3,VDC))
    radius=stats.radius_rad.max();half=radius*np.array([.85,1.,.72])
    # Rotate the perturbation in the plane normal to (1,1,1) in the normalized cell.
    # Each of the three ports has the same maximum normalized amplitude. This is one
    # reproducible section of the full cell; the independent 136-direction experiment remains.
    rows=[]
    for az in np.arange(361.):
        dz=half*np.cos(np.deg2rad(az+np.array([0.,120.,240.])))
        full=np.r_[0.,dz];delphase=full[:,None]-full[None,:]
        enclosure=(weights*delphase**2/np.pi).sum(axis=1)[1:]
        exact=-CELLS*terminal(phase+full)[1:]
        linear=VDC*(curr+jac@dz)
        residual=abs(exact-linear)
        if np.any(residual>enclosure+1.e-6):raise ArithmeticError("A directional bound failed")
        for i in range(3):rows.append((168,radius,az,i+1,*dz,residual[i],enclosure[i]))
    table=pd.DataFrame(rows,columns="slot radius_rad azimuth_deg port phase_A_rad phase_B_rad phase_C_rad observed_W directional_bound_W".split())
    table.to_csv(OUT/(prefix+"directional_taylor_replay.csv"),index=False)
    print(table.groupby("port")[["observed_W","directional_bound_W"]].agg(["min","max"]).to_string())

def separation(tag="M4",prefix="",event_start=False):
    solver=FiniteRackSeparation(arm_budget=12,tag=tag,event_start=event_start)
    old=pd.read_csv(OUT/(prefix+"rack_policy_budget_bounds.csv"))
    num=len(solver.labels);assert num==54
    rows=[]
    for paths in (2,4,6,8,10,12):
        subset=np.flatnonzero(solver.count<=paths)
        explicit=np.min(solver.base[subset]+solver.loss[subset].max(axis=1))
        for first in range(num):
            order=np.r_[first,np.delete(np.arange(num),first)]
            trace=solver.solve(scenario_ids=order,policy_ids=subset)
            if not np.isclose(trace[-1][2],explicit,atol=1e-10,rtol=0):raise ArithmeticError("Minimax mismatch")
            if first==0:
                orig=old[old.arms==paths]
                if not np.allclose(orig[["lower_USD","upper_USD","violation_USD","gap"]],np.array(trace)[:,2:6],rtol=1e-10,atol=1e-10):
                    raise ArithmeticError("The recorded master trace was not reproduced")
            # Keep the actual terminal residual and objective gap. A solved
            # policy/master may terminate with a positive separation on its last trial.
            for k,active,lb,ub,v,gap,which,npoli,nsc,ms in trace:
                rows.append((paths,first,*solver.labels[first],k,k==len(trace),active,lb,ub,v,gap,which,npoli,nsc,explicit))
    data=pd.DataFrame(rows,columns="paths first_scenario first_slot first_port first_severity iteration final active lower_USD upper_USD violation_USD relative_gap worst_scenario policies scenarios exact_USD".split())
    if len(data[data.final])!=324 or (data.relative_gap< -1e-10).any() or (data.violation_USD< -1e-10).any():raise ArithmeticError("Invalid termination history")
    data.to_csv(OUT/(prefix+"paired_separation_starts.csv"),index=False)
    print(data[data.final].groupby("paths").iteration.agg(["min","median","max"]).to_string())
if __name__=="__main__":phases();separation()
