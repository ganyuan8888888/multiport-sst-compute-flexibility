"""Paired four-controller R19a replay under identical workload rate and gang synchrony.

The four controllers use the same committed 14:00 task placement, open-loop workload
and slow bank dispatch. This conditioning isolates the fast controller. It is not an
independent comparison of four complete day-ahead schedules. Each excitation uses
the same periodic, measured per-server samples for all methods. The physical meter
is downstream of the switching-cycle copper loss and the shared AC energy loop.
"""
from copy import copy
from hashlib import sha256
from pathlib import Path
import os
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from mission_waves import MissionWaves
from task_synchrony_trials import shifted_cohort
from broadband_task_control import MeasuredCohort, SpectrumFeedback, replay_full
from matched_fast_optimizer import SampledOutput, actuator_basis, solve_coefficients, endpoint
from paired_control_attribution import realized_timing
from literature_risk_control import metered_action

LOADS=(.85,.925,1.,1.075,1.15)
LAGS=(0.,.25,.5,1.,2.)
SLOT=168
SLEW=100.
SUBSTEPS=128
METRICS=("pcc_sd_kW","bus_sd_V","winding_sd_A","minimum_decay_s","power_guard_kW",
         "slew_guard_kW_s","minimum_energy_kWh","maximum_energy_kWh")


def signature(data):
    return sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def realization(src,fb,name,wave,cmd,substeps):
    if (src.mean+wave).min()<=0:
        raise ArithmeticError("Nonpositive demand in a three-port stress cell")
    if np.max(abs((wave-src.base).sum(0)*src.dt/3600.))>1.e-8:
        raise ArithmeticError("Gang-timing action changed executed work")
    return replay_full(src,fb,name,wave,True,command=cmd,substeps=substeps)


def native_timing(src,fb):
    _,a,_=fb.optimize_timing(False)
    _,b,_=fb.optimize_timing(True)
    wave,shift,_,_=realized_timing(fb,[a,b])
    command,_=fb.apply(np.fft.rfft(wave,axis=0)/src.n)
    return wave,shift,command


def proposed_action(src,fb,plant,wave,native,base_measure):
    # Same pre-existing internal ripple weights and fallback as the deployed
    # proposed policy. Decisions see their own internal limits and waveform only.
    native_metric=base_measure[0]
    best=(native,base_measure,"Native safe control")
    for v_scale,i_scale in ((.005,.15),(.002,.08),(.001,.05)):
        design=copy(plant)
        design.channel=plant.channel.copy()
        design.channel[:,1:4]*=.1/v_scale
        design.channel[:,4:]*=2./i_scale
        z,basis=actuator_basis(design,wave,False)
        anchor=np.fft.rfft(native,axis=0)/src.n
        basis=np.concatenate((basis,anchor[:,:,None]),axis=2)
        try:
            command,_,_=solve_coefficients(src,fb.hardware,design.channel,z,basis,False)
        except ArithmeticError:
            continue
        trial=realization(src,fb,"M4 candidate",wave,command,SUBSTEPS)
        candidate=trial[0]
        if (candidate["bus_sd_V"]<=native_metric["bus_sd_V"]+1.e-11
            and candidate["winding_sd_A"]<=native_metric["winding_sd_A"]+1.e-11
            and candidate["pcc_sd_kW"]<best[1][0]["pcc_sd_kW"]):
            best=(command,trial,f"{v_scale:g} V / {i_scale:g} A")
    return best


def metered_energy(src,standing,signal,reference,seconds=None):
    # Positive requested sign = reduce import, negative = increase import.
    uncontrolled=standing["pcc"]+standing["mean_site_kW"]
    actual=signal["pcc"]+signal["mean_site_kW"]
    req=uncontrolled-reference
    transfer=uncontrolled-actual
    matched=np.minimum(abs(req),np.maximum(0.,np.sign(req)*transfer))
    step=src.dt/3.6
    def integrate(v):
        return float(np.sum(v)*step)
    up=integrate(np.where(req>0,matched,0.))
    down=integrate(np.where(req<0,matched,0.))
    requested=integrate(abs(req))
    residual=integrate(abs(actual-reference))
    excess=integrate(np.maximum(0.,np.sign(req)*transfer-abs(req)))
    wrong=integrate(np.maximum(0.,-np.sign(req)*transfer))
    if seconds is not None:
        n=round(1./src.dt)
        def bins(values):
            return np.asarray(values).reshape(-1,n).sum(axis=1)*step
        second_request=bins(abs(req))
        second_delivered=bins(matched)
        second_residual=bins(abs(actual-reference))
        seconds.extend(dict(second=i,requested_Wh=need,delivered_Wh=done,
                            absolute_tracking_error_Wh=error) for i,(need,done,error)
                       in enumerate(zip(second_request,second_delivered,second_residual)))
    if not np.isclose(residual,requested-(up+down)+excess+wrong,atol=1.e-8):
        raise ArithmeticError("Signed PCC movement, overshoot and remaining request do not close")
    return dict(request_Wh=requested,delivered_up_Wh=up,delivered_down_Wh=down,
                delivered_Wh=up+down,delivered_pct=100.*(up+down)/requested,
                overshoot_Wh=excess,reverse_Wh=wrong,absolute_tracking_error_Wh=residual,
                signed_work_Wh=integrate(transfer),setpoint_kW=reference)


def four_policies(src,fb,plant,reserve,ratio,lag,rho,jitter):
    zero=np.zeros_like(src.base)
    bare=realization(src,fb,"Fixed commitment",src.base,zero,SUBSTEPS)
    reference=float(endpoint(fb.m,fb.m.x)[0])
    zero_shift=np.zeros(len(src.jobs),int)
    metered,values,journal=metered_action(src,fb,reserve,SLEW,incremental=True)
    m1=realization(src,fb,"M1",src.base,metered,SUBSTEPS)
    ends=m1[1]["pcc"][round(1/src.dt)-1::round(1/src.dt)]
    meter_check=np.max(abs(np.diff(ends[2:])-np.diff(values[2:])))
    if meter_check>.1 or len(journal)!=300:raise ArithmeticError("Causal meter and independent physical replay disagree")
    wave,shifts,fallback=native_timing(src,fb)
    m3=realization(src,fb,"Native dynamic safety",wave,fallback,SUBSTEPS)
    chosen,m4,label=proposed_action(src,fb,plant,wave,fallback,m3)
    # The pre-fault operating point is held fixed. Both ablation arms have the
    # same normal policy here; replay the issued waveform on a separate plant solve.
    strict_m3=realization(src,fb,"Dynamic normal operation",wave,chosen,SUBSTEPS)
    runs=(("M1","One-second aggregate meter with held storage",src.base,zero_shift,metered,m1),
          ("M2","Issued slow commitment",src.base,zero_shift,zero,bare),
          ("M3",label,wave,shifts,chosen,strict_m3),
          ("M4",label,wave,shifts,chosen,m4))
    rows=[];convergence=[];intervals=[]
    # Centre and four corners are chosen by factor levels before simulation.
    validate=(ratio==1. and lag==1.) or (ratio in (LOADS[0],LOADS[-1]) and lag in (LAGS[0],LAGS[-1]))
    if validate:bare64=realization(src,fb,"Fixed 64",src.base,zero,SUBSTEPS//2)
    common=dict(load_multiplier=ratio,lag_multiplier=lag,slot=SLOT,lag_RMS_s=jitter,
                measured_pair_correlation=rho,input_hash=signature(src.base),
                initial_energy_hash=signature(src.initial_energy),mean_power_hash=signature(src.mean),
                source_PCC_reserve_kW=reserve,slew_limit_kW_s=SLEW,internal_substeps=SUBSTEPS)
    for name,design,signal,issued,command,(metric,observed) in runs:
        seconds=[]
        energy=metered_energy(src,bare[1],observed,reference,seconds)
        intervals.extend(dict(load_multiplier=ratio,lag_multiplier=lag,method=name,**s) for s in seconds)
        rows.append(dict(**common,method=name,design=design,**energy,**{k:metric[k] for k in METRICS},
                         rms_input_kW=np.std(src.base.sum(1)),shifted_gangs=np.count_nonzero(issued),
                         command_hash=signature(command),max_meter_ramp_crosscheck_kW=meter_check if name=="M1" else np.nan))
        if validate:
            coarse=bare64 if name=="M2" else realization(src,fb,name,signal,command,SUBSTEPS//2)
            comparison=metered_energy(src,bare64[1],coarse[1],reference)
            convergence.append(dict(load_multiplier=ratio,lag_multiplier=lag,method=name,
                    delivered_64_Wh=comparison["delivered_Wh"],delivered_128_Wh=energy["delivered_Wh"],
                    PCC_SD_64_kW=coarse[0]["pcc_sd_kW"],PCC_SD_128_kW=metric["pcc_sd_kW"],
                    decay_64_s=coarse[0]["minimum_decay_s"],decay_128_s=metric["minimum_decay_s"]))
    return rows,convergence,intervals


def validate_records(table,checks):
    group=["load_multiplier","lag_multiplier"]
    if len(table)!=100 or table.duplicated(group+["method"]).any() or len(checks)!=20:
        raise ArithmeticError("Incomplete paired controller population")
    expected={(r,t,m) for r in LOADS for t in LAGS for m in ("M1","M2","M3","M4")}
    if set(table[group+["method"]].itertuples(index=False,name=None))!=expected:
        raise ArithmeticError("Factor level or controller mismatch")
    subset={(r,t,m) for r,t,m in expected if (r==1. and t==1.) or (r in (LOADS[0],LOADS[-1]) and t in (LAGS[0],LAGS[-1]))}
    if set(checks[group+["method"]].itertuples(index=False,name=None))!=subset:
        raise ArithmeticError("Missing independent time-step cross-check")
    quantities=["request_Wh","delivered_Wh","overshoot_Wh","reverse_Wh","absolute_tracking_error_Wh"]
    if not np.isfinite(table[quantities+list(METRICS)]).all().all() or (table[quantities]<-1.e-8).any().any():
        raise ArithmeticError("Invalid physical measurement")
    if not np.allclose(table.absolute_tracking_error_Wh,table.request_Wh-table.delivered_Wh+table.overshoot_Wh+table.reverse_Wh,
                       rtol=1.e-11,atol=1.e-8):raise ArithmeticError("Tracking error ledger disagrees")
    for k in ("input_hash","mean_power_hash","initial_energy_hash","request_Wh","setpoint_kW"):
        if table.groupby(group)[k].nunique().ne(1).any():raise ArithmeticError("Unmatched "+k)
    if (table.groupby(group).method.nunique()!=4).any() or not table.delivered_pct.between(0,100.+1e-9).all():
        raise ArithmeticError("Four-controller delivery comparison is inconsistent")
    wide=table.pivot(index=group,columns="method",values="delivered_Wh")
    if not np.allclose(wide.M4,wide.M3,rtol=0.,atol=1e-8):
        raise ArithmeticError("Same normal-state law and common commitment produced unequal ablation arms")
    if table.loc[table.method=="M2","delivered_Wh"].abs().max()>1.e-8:
        raise ArithmeticError("A frozen, unregulated commitment reported a delivered fast action")
    if table[["power_guard_kW","slew_guard_kW_s","minimum_energy_kWh"]].min().min() < -1.e-6 or table.maximum_energy_kWh.max()>200.+1.e-6:
        raise ArithmeticError("An evaluated controller exceeded common storage limits")


def validate_intervals(data,per_second):
    ids=["load_multiplier","lag_multiplier","method"]
    totals=per_second.groupby(ids)[["requested_Wh","delivered_Wh","absolute_tracking_error_Wh"]].sum()
    if (len(per_second)!=30000 or per_second.duplicated(ids+["second"]).any() or
        not per_second.second.between(0,299).all() or not per_second.groupby(ids).size().eq(300).all()):
        raise ArithmeticError("Incomplete one-second trace")
    if not np.allclose(totals.to_numpy(),data.set_index(ids).sort_index()[["request_Wh","delivered_Wh","absolute_tracking_error_Wh"]].to_numpy(),rtol=1e-12,atol=1e-10):
        raise ArithmeticError("One-second measurements do not sum to the 300 s energy")


def main():
    source=MeasuredCohort("M4ramp14",SLOT)
    machine=MissionWaves("M4ramp14")
    reserve=float(pd.read_csv(OUT/"reference_M1_reserve_mpc.csv").set_index("slot15").loc[SLOT//3,"reserve_kW"])
    rows=[];convergence=[];intervals=[]
    for ratio in LOADS:
        operating=copy(source);operating.mean=source.mean*ratio
        fb=SpectrumFeedback(operating);fb.hardware.slew=SLEW
        plant=SampledOutput(fb)
        for lag in LAGS:
            started=time.monotonic()
            cell,jitter,rho=shifted_cohort(source,machine,lag)
            cell.mean=operating.mean
            fb.src=cell
            vals,checks,seconds=four_policies(cell,fb,plant,reserve,ratio,lag,rho,jitter)
            rows.extend(vals);convergence.extend(checks);intervals.extend(seconds)
            print(f"load {ratio:g}, lag {lag:g}: "+", ".join(f"{r['method']} {r['delivered_pct']:.2f}%" for r in vals)+f" ({time.monotonic()-started:.1f} s)",flush=True)
    data=pd.DataFrame(rows);level=pd.DataFrame(convergence)
    validate_records(data,level)
    per_second=pd.DataFrame(intervals)
    validate_intervals(data,per_second)
    for frame,name in ((data,"r19a_paired_controllers.csv"),(level,"r19a_paired_step_check.csv"),(per_second,"r19a_paired_seconds.csv")):
        path=OUT/name;temporary=path.with_suffix(".csv.part")
        frame.to_csv(temporary,index=False);os.replace(temporary,path)


if __name__=="__main__":
    with threadpool_limits(1):
        main()
