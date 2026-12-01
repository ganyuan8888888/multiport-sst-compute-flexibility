"""Common normal-state pulse compensation subject to each schedule's native ripple levels.

Keep the admitted macro schedule, gang placements and bank ratings. The predictor
and compensator are evaluated over a known, pre-scheduled task trace. Among real
trajectories whose bus and winding RMS fluctuation do not exceed M4's original
controller, select the smallest measured PCC fluctuation. No comparator output
enters this design. All trials, including the original executable action, are saved.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort, SpectrumFeedback, replay_full
from matched_fast_optimizer import SampledOutput, actuator_basis, solve_coefficients
from inputs import OUT

def run(method="M4ramp14"):
    if method not in ("M3","M4ramp14"):
        raise ValueError("The normal-state spectral controller is shared by M3 and M4")
    src=MeasuredCohort(method,168)
    fb=SpectrumFeedback(src)
    plant=SampledOutput(fb)
    native="frozen_fast_M3" if method=="M3" else "prior_proposed_fast_M4ramp14"
    old=np.load(OUT/(native+".npz"))
    first=np.load(OUT/f"precision_fast_{method}.npz")
    attempts=[];accepted=[];waves={"time":old["time"]}
    for percent in (25,50,100):
        key=f"{percent}_{method}_"
        fb.hardware.slew=4.*percent
        candidates={}
        for tag,source in (("Native",old),("Grid-weighted",first)):
            candidates[tag]=(source[key+"load"],source[key+"battery"])
        for wave_name,source in (("native timing",old),("grid timing",first)):
            wave=source[key+"load"]
            if wave_name=="grid timing" and np.array_equal(wave,old[key+"load"]):
                continue
            for v_scale,i_scale in ((.005,.15),(.002,.08),(.001,.05)):
                # Rescale the measured output channels in both basis construction
                # and coefficient optimization. The evaluation below uses SI units.
                adjusted=object.__new__(SampledOutput)
                adjusted.src=src
                h=plant.channel.copy();h[:,1:4]*=.1/v_scale;h[:,4:]*=2./i_scale
                adjusted.channel=h
                z,basis=actuator_basis(adjusted,wave,False)
                # Include the original realizable command for this exact task wave.
                anchor=np.fft.rfft(source[key+"battery"],axis=0)/src.n
                basis=np.concatenate((basis,anchor[:,:,None]),axis=2)
                tag=f"{wave_name} {v_scale:g} V {i_scale:g} A"
                try:
                    cmd,_,_=solve_coefficients(src,fb.hardware,h,z,basis,False)
                except ArithmeticError as exc:
                    attempts.append(dict(method=method,percent=percent,design=tag,status=str(exc)))
                    continue
                candidates[tag]=(wave,cmd)
        reference=None;best=None
        for tag,(wave,cmd) in candidates.items():
            metrics,record=replay_full(src,fb,method,wave,True,command=cmd,substeps=128)
            if np.max(abs((wave-src.base).sum(0)*src.dt/3600.))>1e-8:
                raise ArithmeticError("Work conservation")
            if reference is None:reference=metrics
            allow=all(metrics[m]<=reference[m]+1.e-11 for m in ("bus_sd_V","winding_sd_A"))
            attempts.append(dict(method=method,percent=percent,design=tag,
                    status="admissible" if allow else "exceeds original internal ripple",**metrics))
            if allow and (best is None or metrics["pcc_sd_kW"]<best[1]["pcc_sd_kW"]):
                best=(tag,metrics,record)
        tag,metric,record=best
        print(percent,tag,metric["pcc_sd_kW"],metric["bus_sd_V"],metric["winding_sd_A"],flush=True)
        accepted.append(dict(method=method,slot=src.slot,ramp_fraction=percent/100.,design=tag,**metric))
        for k in ("load","battery","pcc","voltage","winding","decay"):
            waves[key+k]=record[k]
    prefix="strict_M3" if method=="M3" else "proposed"
    pd.DataFrame(attempts).to_csv(OUT/f"{prefix}_internal_trials.csv",index=False)
    pd.DataFrame(accepted).to_csv(OUT/f"{prefix}_internal_dispatch.csv",index=False)
    np.savez_compressed(OUT/f"{prefix}_internal_dispatch.npz",**waves)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--method", choices=("M3","M4ramp14"), default="M4ramp14")
    with threadpool_limits(1):run(parser.parse_args().method)
