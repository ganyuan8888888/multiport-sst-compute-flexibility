"""R19a sensitivity to phase forecast error with a fixed, pre-issued feedforward command.

The nominal subsecond pattern is used once to choose shift offsets and a bank reference.
At execution only the within-gang node lags change. The M1 meter sees the actual
past import. Both feedforward policies keep their nominal command and job shifts.
The five cases are a deterministic stress test on this recorded cohort.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from mission_waves import MissionWaves
from task_synchrony_trials import shifted_cohort
from broadband_task_control import MeasuredCohort,SpectrumFeedback
from matched_fast_optimizer import SampledOutput,endpoint
from literature_risk_control import metered_action
from r19a_paired_controllers import (LAGS,SLOT,SLEW,SUBSTEPS,signature,
    realization,native_timing,proposed_action,metered_energy)


def run():
    source=MeasuredCohort("M4ramp14",SLOT)
    machine=MissionWaves("M4ramp14")
    nominal,_,_=shifted_cohort(source,machine,1.)
    feedback=SpectrumFeedback(nominal);feedback.hardware.slew=SLEW
    plant=SampledOutput(feedback)
    wave,shifts,native=native_timing(nominal,feedback)
    base=realization(nominal,feedback,"Native",wave,native,SUBSTEPS)
    selected,_,label=proposed_action(nominal,feedback,plant,wave,native,base)
    reserve=pd.read_csv(OUT/"reference_M1_reserve_mpc.csv").set_index("slot15").loc[SLOT//3,"reserve_kW"]
    fixed_data=pd.read_csv(OUT/"r19a_paired_controllers.csv").query("load_multiplier==1").set_index(["lag_multiplier","method"])
    target=float(endpoint(feedback.m,feedback.m.x)[0])
    zero=np.zeros_like(wave);rows=[]
    for lag in LAGS:
        cell,jitter,rho=shifted_cohort(source,machine,lag)
        feedback.src=cell
        reference=realization(cell,feedback,"Standing",cell.base,zero,SUBSTEPS)
        observed,_,journal=metered_action(cell,feedback,reserve,SLEW,incremental=True)
        at_limit=sum(abs(second[4])>=reserve-1.e-8 for second in journal)
        for method,action,samples in (("M1",observed,cell.base),("M2",zero,cell.base),
                                      ("M3",selected,cell.clocked(shifts)),("M4",selected,cell.clocked(shifts))):
            actual=reference if method=="M2" else realization(cell,feedback,method,samples,action,SUBSTEPS)
            energy=metered_energy(cell,reference[1],actual[1],target)
            master=fixed_data.loc[lag,method]
            if signature(cell.base)!=master.input_hash or abs(master.request_Wh-energy["request_Wh"])>1.e-8:
                raise ArithmeticError("Different excitation or meter basis")
            if (method in ("M1","M2") or lag==1.) and (signature(action)!=master.command_hash or abs(master.delivered_Wh-energy["delivered_Wh"])>1.e-7):
                raise ArithmeticError("Issued nominal command does not reproduce its original result")
            rows.append(dict(lag_multiplier=lag,load_multiplier=1.,method=method,design_lag=1.,
                input_hash=signature(cell.base),command_hash=signature(action),jitter_RMS_s=jitter,
                source_reserve_kW=reserve if method=="M1" else np.nan,
                seconds_at_M1_reserve_limit=at_limit if method=="M1" else np.nan,
                node_pair_correlation=rho,**energy,pcc_sd_kW=actual[0]["pcc_sd_kW"],
                minimum_decay_s=actual[0]["minimum_decay_s"],retuned_rate_pct=master.delivered_pct))
        print(f"unannounced lag {lag:g}: "+", ".join(f"{r['method']} {r['delivered_pct']:.2f}%" for r in rows[-4:]),flush=True)
    data=pd.DataFrame(rows)
    if len(data)!=20 or data.duplicated(["method","lag_multiplier"]).any() or data.query("method in ['M3','M4']").groupby("method").command_hash.nunique().max()!=1:
        raise ArithmeticError("Prior command was changed after the perturbation")
    data.to_csv(OUT/"r19a_unannounced_timing.csv",index=False)
    # All three original published M1 actions must survive the meter refactoring bit-for-bit.
    issued=MeasuredCohort("M1",SLOT)
    meter=SpectrumFeedback(issued)
    with np.load(OUT/"held_fast_M1.npz") as official:
        for slope in (100.,200.,400.):
            u,_,_=metered_action(issued,meter,reserve,slope,incremental=True)
            if not np.array_equal(u,official[f"{int(slope/4)}_M1_battery"]):
                raise ArithmeticError("Archived M1 command changed")
    print("Held-command M1 actions at 100, 200 and 400 kW/s matched bit-for-bit.",flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
