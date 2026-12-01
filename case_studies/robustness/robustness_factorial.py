"""Independently perturb task ripple and mean power, and fault energy and temperature.

The first trial replays measured 300 s native and retimed M4 waveforms at the
same perturbed mean. The second varies physical battery capacity, initial SOC and
pre-isolation cold-plate temperature on identical recorded recovery demands.
"""
from dataclasses import replace
from itertools import product
from copy import copy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort,SpectrumFeedback,replay_full
from case_recovery_sections import OpenPortDynamics
from region_certificate import history
from recovery import snapshot,kernel,replay
from inputs import OUT

def workload():
    src=MeasuredCohort("M4ramp14",168)
    a=np.load(OUT/"internal_fast_M4ramp14.npz")
    shifted=a["25_M4ramp14_load"]
    compensator=a["25_M4ramp14_battery"]
    out=[]
    for ratio in (.85,1.,1.15):
        issued=copy(src);issued.mean=ratio*src.mean
        standing=copy(issued);standing.base_battery=np.zeros(3)
        f0=SpectrumFeedback(standing);f1=SpectrumFeedback(issued);f1.hardware.slew=100.
        for intensity in (.6,1.,1.4):
            if np.min(issued.mean+intensity*shifted)<0:raise ArithmeticError("Negative task demand")
            u,scale=f1.hardware.admissible(intensity*compensator)
            m0,s0=replay_full(standing,f0,"Standing",intensity*src.base,False,substeps=128)
            m1,s1=replay_full(issued,f1,"Issued",intensity*shifted,True,command=u,substeps=128)
            if np.max(abs((s1["load"]-s0["load"]).mean(0)))>1e-7:raise ArithmeticError("Task energy mismatch")
            p0=s0["mean_site_kW"]+s0["pcc"];p1=s1["mean_site_kW"]+s1["pcc"]
            out.append(dict(slot=168,load_multiplier=ratio,fluctuation_multiplier=intensity,
                standing_min_decay_s=m0["minimum_decay_s"],issued_min_decay_s=m1["minimum_decay_s"],
                upward_release_kWh=np.maximum(p0-p1,0.).sum()*src.dt/3600.,
                downward_release_kWh=np.maximum(p1-p0,0.).sum()*src.dt/3600.,
                net_release_kWh=(p0-p1).sum()*src.dt/3600.,actuator_scale=scale,
                standing_PCC_sd_kW=m0["pcc_sd_kW"],issued_PCC_sd_kW=m1["pcc_sd_kW"],
                peak_work_difference_kWh=max(abs((s1["load"]-s0["load"]).sum(0)))*src.dt/3600.))
    table=pd.DataFrame(out)
    if np.max(abs(table.upward_release_kWh-table.downward_release_kWh-table.net_release_kWh))>1e-9:
        raise ArithmeticError("Signed flexibility does not conserve energy")
    table.to_csv(OUT/"r19a_independent_task_factors.csv",index=False)

def storage_temperature():
    data=pd.read_csv(OUT/"coordinated_recovery_missions.csv")
    day=dict(np.load(OUT/"day_M4ramp14.npz"));inference=np.load(OUT/"day_input.npz")["inference"]
    eff=np.sqrt(.85);hours=15./3600.;res=[]
    shifts=(0.,7.5,15.)
    shocks=list(product((0,1),repeat=6))
    for slot,fault in product((96,168),range(3)):
        trace=data[(data.slot==slot)&(data.port==fault+1)].sort_values("sec")
        gross=trace[["load_"+p for p in "ABC"]].to_numpy()
        used=gross-450.*trace[["util_"+p for p in "ABC"]].to_numpy()
        initial=history(day,slot)
        initialT=initial.ambient+initial.sink+initial.theta.sum(1)
        # Verify reconstruction against temperatures in the original 15 s trace.
        check=OpenPortDynamics(fault,initial)
        replayT=np.array([check.advance(g,b,15.)[1] for g,b in zip(gross,used)])
        if (len(trace)!=120 or np.max(abs(replayT-trace[["T_"+p for p in "PABC"]].to_numpy()))>1.e-6):
            raise ArithmeticError("Thermal path drift after isolation")
        for capacity,soc in product((100.,150.,200.),(.2,.55,.9)):
            energy=np.full(3,capacity*soc);energy[fault]=0.
            base=OpenPortDynamics(fault,initial)
            hotter=[OpenPortDynamics(fault,replace(initial,sink=initial.sink+dT)) for dT in shifts[1:]]
            weakest=np.inf;peak=initialT.max()+np.array(shifts)
            curtailed=0.;over=0.;hmin=energy[base.ok].min()
            for g,request in zip(gross,used):
                actual=np.clip(request,-np.minimum(100.,(capacity-energy)/(hours*eff)),np.minimum(100.,energy*eff/hours))
                actual[fault]=0.
                curtailed+=np.sum(abs(request-actual))*hours
                energy-=hours*np.where(actual>=0,actual/eff,actual*eff)
                hmin=min(hmin,energy[base.ok].min())
                rms,tj,alpha=base.advance(g,actual,15.)
                weakest=min(weakest,alpha);over=max(over,max(abs(g-actual))-450.)
                peak[0]=max(peak[0],tj.max())
                for j,obj in enumerate(hotter,1):
                    peak[j]=max(peak[j],obj.advance_temperature(rms,15.).max())
            for j,dT in enumerate(shifts):
                cap,e,h,debt=snapshot(fault,day["seats"][slot],np.full(3,capacity*soc),
                          initialT[1:]+dT,day["pending"][slot,fault],inference[slot])
                tab=kernel(cap,6)
                feasible=0
                for shock in shocks:
                    remaining=replay(cap,e,h,debt,shock,tab)[-1,0]
                    feasible+=int(remaining==0)
                res.append(dict(slot=slot,failed_port=fault+1,capacity_per_bank_kWh=capacity,initial_SOC=soc,
                    initial_plate_offset_K=dT,peak_junction_C=peak[j],remaining_thermal_margin_K=88.-peak[j],
                    min_decay_s=weakest,min_surviving_energy_kWh=hmin,energy_constrained_command_kWh=curtailed,
                    maximum_port_excess_kW=over,service_capacity_units=cap,target_debt_units=debt,
                    robust_recoverable_units=int(tab[0,e,h,0]),completed_paths_of_64=feasible))
    table=pd.DataFrame(res)
    if table.min_surviving_energy_kWh.min()<-1.e-7 or len(table)!=162:
        raise ArithmeticError("Battery/thermal factor grid incomplete")
    covered=table.robust_recoverable_units>=table.target_debt_units
    if np.any(covered&(table.completed_paths_of_64!=64)):raise ArithmeticError("Inverse/forward inconsistency")
    table.to_csv(OUT/"r19b_storage_heat_factors.csv",index=False)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if sys.argv[1]=="workload":workload()
        elif sys.argv[1]=="energy":storage_temperature()
        else:raise ValueError(sys.argv[1])
