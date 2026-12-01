"""Benchmark the physical workpoint solve as the number of simultaneously active windings changes."""
from time import perf_counter_ns
import numpy as np
import pandas as pd
from scipy.optimize import root
from threadpoolctl import threadpool_limits
from electrical import L,B,FS,VDC,CELLS,terminal,exact_cycle,harmonic,flow_phi
from inputs import OUT

def run():
    day=np.load(OUT/"day_M4cert.npz")
    # Hold site input power at the measured four-port schedule and split it among
    # 2–5 secondary bridges. Added bridges repeat the original A/B/C module sequence.
    total=(day["load"]-day["battery"]).sum(1)*1000.
    native=(day["load"]-day["battery"])*1000.
    slots=np.arange(0,288,6)
    if (total[slots]<=0).any():raise ValueError("Positive import required")
    leakage=np.diag(L)-1.85e-3
    rows=[]
    for n in (3,4,5,6):
        fmap=np.r_[0,1+np.arange(n-1)%3]
        repeats=np.bincount(fmap[1:]-1,minlength=3)
        leak=leakage[fmap]
        matrix=np.linalg.inv(np.diag(leak)+1.85e-3*np.ones((n,n)))
        if n==4 and not np.allclose(matrix,B,rtol=1e-12):raise ArithmeticError("Four-winding limit")
        volt=np.full(n,VDC)
        for t in slots:
            site=native[t,fmap[1:]-1]/repeats[fmap[1:]-1]
            site=site*total[t]/site.sum()
            samples=[]
            for trial in range(5):
                start=perf_counter_ns()
                eq=lambda x:-CELLS*terminal(np.r_[0.,x],volt,matrix,FS)[1:]-site
                sol=root(eq,np.zeros(n-1),tol=2e-11)
                phase=np.r_[0.,sol.x]
                power,rms,knots,_,_=exact_cycle(phase/(2*np.pi),volt,matrix,return_trace=True)
                end=perf_counter_ns()
                if trial:samples.append((end-start)/1000.)
            if np.max(abs(eq(sol.x)))>2e-4 or abs(phase).max()>1.5:raise ArithmeticError("Phase branch")
            ref,irms=harmonic(phase/(2*np.pi),volt,matrix,nh=3001)
            e=max(abs(-power[1:]*CELLS-site))
            if e>1.e-3 or np.max(abs(irms-rms))>1.e-5 or abs(power.sum())>1.e-6:
                raise ArithmeticError("Independent integral checks: "+str((n,t,e,max(abs(irms-rms)))))
            if n==4 and np.max(abs(phase-flow_phi(native[t])))>1.e-7:raise ArithmeticError("Four-port native schedule")
            rows.append(dict(total_ports=n,secondaries=n-1,slot=t,total_import_kW=site.sum()/1000.,
                median_workpoint_us=np.median(samples),positive_width_intervals=len(knots)-1,nfev=sol.nfev,
                max_transfer_error_W=e,max_independent_rms_error_A=max(abs(irms-rms)),
                max_independent_power_error_W=max(abs(power-ref)),max_winding_rms_A=rms.max()))
    pd.DataFrame(rows).to_csv(OUT/"physical_port_scaling.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
