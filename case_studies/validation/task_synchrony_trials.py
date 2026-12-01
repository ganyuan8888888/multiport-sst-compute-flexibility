"""Change intra-gang timing at fixed node traces/energy and separately perturb load."""
from copy import copy
from dataclasses import replace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort, SpectrumFeedback, replay_full
from mission_waves import MissionWaves
from inputs import OUT


def shifted_cohort(source,machine,spread):
    trial=copy(source);trial.jobs=[];trial.base=np.zeros_like(source.base)
    dispersion=[];corr=[];ticks=np.arange(source.n)
    for src,job in zip(source.jobs,machine.signals[source.slot]):
        if src.job!=job.origin:raise ArithmeticError("Gang or event order changed")
        age=source.slot-job.start
        row=machine.samples[job.record]
        # Periodic recorded window. Rotate the same per-node sample sequence to preserve
        # every node's energy, marginal distribution and individual power spectrum exactly.
        common=(job.offset+source.n*age)%len(row)
        ref=row[(common+ticks)%len(row)]
        ref=(ref-ref.mean())*.001*job.amplitude(age)
        lags=np.rint(spread*np.asarray(job.inter_node_lags)).astype(int)
        arr=np.stack([np.roll(ref,-lag) for lag in lags])
        partial=arr.sum(0);trial.base[:,src.port]+=partial
        trial.jobs.append(replace(src,samples=partial))
        dispersion.extend((lags-lags.mean())**2)
        if len(arr)>1 and ref.std()>1e-8:
            c=np.corrcoef(arr)
            corr.extend(c[np.triu_indices(len(arr),1)])
    trial.gang_spectra=np.array([np.fft.rfft(j.samples)/trial.n for j in trial.jobs])
    trial.base_spectrum=np.fft.rfft(trial.base,axis=0)/trial.n
    return trial,np.sqrt(np.mean(dispersion))*trial.dt,float(np.mean(corr)) if corr else 1.


def run():
    source=MeasuredCohort("M4ramp14",168);machine=MissionWaves("M4ramp14")
    out=[]
    for spread in (0.,.25,.5,1.,2.):
        probe,jitter,rho=shifted_cohort(source,machine,spread)
        if abs(probe.base.mean(0)).max()>1e-8:raise ArithmeticError("Unequal per-port mean")
        for ratio in (.85,.925,1.,1.075,1.15):
            src=copy(probe);src.mean=ratio*source.mean
            standing=copy(src);standing.base_battery=np.zeros(3)
            f0=SpectrumFeedback(standing);f1=SpectrumFeedback(src);f1.hardware.slew=100.
            # The policy is re-evaluated for each synchronization condition with the
            # same causal ordering, actuator limits, finite gang delay and objective.
            shifted,shifts,_=f1.optimize_timing(True)
            _,cmdscale=f1.apply(np.fft.rfft(shifted,axis=0)/src.n)
            first,raw=replay_full(standing,f0,"Standing",src.base,False,substeps=128)
            second,applied=replay_full(src,f1,"Spectral scheduling and storage",shifted,True,substeps=128)
            diff=(raw["pcc"]+raw["mean_site_kW"])-(applied["pcc"]+applied["mean_site_kW"])
            up=np.maximum(0.,diff).sum()*src.dt/3600.
            down=np.maximum(0.,-diff).sum()*src.dt/3600.
            if np.max(abs((shifted-src.base).mean(0)))>1e-8:raise ArithmeticError("Execution energy changed")
            ac=diff-diff.mean()
            ac_up=np.maximum(ac,0.).sum()*src.dt/3600.
            ac_down=np.maximum(-ac,0.).sum()*src.dt/3600.
            if abs(ac_up-ac_down)>1.e-9:raise ArithmeticError("Fast flexibility energy did not balance")
            out.append((168,spread,ratio,jitter,rho,src.base.sum(1).std(),first["minimum_decay_s"],second["minimum_decay_s"],
                        up,down,up-down,first["pcc_sd_kW"],second["pcc_sd_kW"],int(np.count_nonzero(shifts)),cmdscale,
                        ac_up,ac_down,diff.mean()))
    table=pd.DataFrame(out,columns="slot lag_multiplier load_multiplier rms_intragang_delay_s mean_pair_correlation unregulated_input_sd_kW standing_decay_s active_decay_s upward_release_kWh downward_release_kWh net_release_kWh standing_PCC_sd_kW active_PCC_sd_kW shifted_gangs storage_scale fast_up_kWh fast_down_kWh mean_release_kW".split())
    if len(table)!=25 or table.duplicated(["lag_multiplier","load_multiplier"]).any():raise ArithmeticError("Missing independent synchrony conditions")
    table.to_csv(OUT/"r19a_task_synchrony_trials.csv",index=False)

def daily():
    machine=MissionWaves("M4ramp14")
    rows=[]
    for hour in range(24):
        slot=12*hour;source=MeasuredCohort("M4ramp14",slot)
        for spread in (0.,.25,.5,1.,2.):
            src,delay,corr=shifted_cohort(source,machine,spread)
            fp=SpectrumFeedback(src);fp.hardware.slew=100.
            timed,shifts,_=fp.optimize_timing(True)
            base,raw=replay_full(src,fp,"Fixed commitment",src.base,False,substeps=128)
            active,applied=replay_full(src,fp,"Timing and storage",timed,True,substeps=128)
            # Both laws see the same scheduled site import, slow bank dispatch and SOC.
            # The integral is over an actual 300 s block. These are 24 independent
            # windows, not an extrapolation of five-minute energy to a whole hour.
            diff=(raw["pcc"]+raw["mean_site_kW"])-(applied["pcc"]+applied["mean_site_kW"])
            scale=src.dt/3.6
            rows.append((hour,slot,spread,delay,corr,sum(src.mean),src.base.sum(axis=1).std(),
                active["minimum_decay_s"],base["minimum_decay_s"],np.maximum(diff,0.).sum()*scale,
                np.maximum(-diff,0.).sum()*scale,base["pcc_sd_kW"],active["pcc_sd_kW"],
                int(np.count_nonzero(shifts)),active["power_guard_kW"],active["slew_guard_kW_s"]))
    data=pd.DataFrame(rows,columns="hour slot lag_multiplier measured_delay_s mean_pair_correlation load_kW unregulated_input_sd_kW active_decay_s standing_decay_s upward_Wh downward_Wh standing_PCC_sd_kW active_PCC_sd_kW shifted_gangs power_guard_kW slew_guard_kW_s".split())
    if len(data)!=120 or data.duplicated(["hour","lag_multiplier"]).any():raise ArithmeticError("Incomplete daily synchrony replay")
    data.to_csv(OUT/"r19a_hourly_synchrony_windows.csv",index=False)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "daily" in sys.argv:daily()
        else:run()
