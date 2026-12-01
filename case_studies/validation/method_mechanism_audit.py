"""Verify decision-path separation using actual scheduled jobs, rack choices and local AC dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import dispatch
import rack_transfer as racks
from inputs import OUT
from network import background,sweep

METHODS=("M1","M2","M3","M4")
def run():
    audit=[];timing=[];bg=background()
    for m in METHODS:
        source=racks.rack_loads(m);day=source[-1];p=day["pg"];node=int(day["node"])
        with TemporaryDirectory(prefix="sst_decision_") as directory:
            with patch.object(dispatch,"kernel",wraps=dispatch.kernel) as inverse:
                dispatch.assignment(m,39,Path(directory)/"admission.npz",24.)
                calls=inverse.call_count
        with patch.object(racks,"preventive",wraps=racks.preventive) as armed:
            for slot in (48,96,144,168,216,252):
                masks=[racks.decide_fault(m,slot,j,source)[0] for j in range(3)]
                if any(v!=masks[0] for v in masks):raise ArithmeticError("Fault identity leaked into a normal decision")
            rack_calls=armed.call_count
        if (calls>0)!=(m=="M4") or (rack_calls>0)!=(m=="M4"):
            raise ArithmeticError("Unexpected access to a normal-stage foreknowledge mechanism")
        audit.append((m,39,calls,18,rack_calls,True))
        for slot in range(len(p)):
            st=perf_counter();q=0.;weight=1. if m in ("M3","M4") else .85
            for j in range(10):
                # Two AC solves share the bus admittances but have independent Newton operating points.
                v=sweep(np.repeat(bg[slot],2),np.repeat(p[slot],2),np.array([q,q+1]),node)[0]
                du=v[1]-v[0];dq=-np.dot(v[0]-1.,du)/(du@du+1.2e-9/weight)
                lim=np.sqrt(max(0.,(1250.*v[0,node-1])**2-p[slot]**2))
                qn=np.clip(q+dq,-lim,lim)
                if abs(qn-q)<.005:
                    q=qn
                    break
                q=qn
            ms=1000.*(perf_counter()-st)
            if abs(q-day["q"][slot])>.012:raise ArithmeticError(f"Online dispatch mismatch {m} {slot} {q} {day['q'][slot]}")
            timing.append((m,slot,ms,q,j+1))
    pd.DataFrame(audit,columns="method trial_jobs pre_fault_inverse_calls fault_trials pre_fault_rack_search_calls causal_mask".split()).to_csv(OUT/"method_mechanism_audit.csv",index=False)
    pd.DataFrame(timing,columns="method slot solve_ms reactive_kvar newton_steps".split()).to_csv(OUT/"online_voltage_solve.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(1):run()
