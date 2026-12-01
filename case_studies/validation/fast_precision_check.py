"""Repeat complete 300 s waveforms at different TR-BDF2 steps and measure planned R17 observables."""
from study_paths import CONFIG
import argparse
import json
from hashlib import sha256
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from broadband_task_control import MeasuredCohort,SpectrumFeedback,replay_full
from electrical import BusModel,VDC
from inputs import OUT

def margin(src,wave,command):
    freqs=np.geomspace(.15,600.,49)
    value=np.inf
    for block in np.array_split(np.arange(src.n),60):
        work=1000.*(src.mean+wave[block].mean(0))
        storage=1000.*(src.base_battery+command[block].mean(0))
        plant=BusModel(work,storage)
        value=min(value,min(plant.nodal(f)[1] for f in freqs))
    return value

def action_hash(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

def run(method, fixed_baseline=False, prior_proposed=False, internal=False, metered=False, held=False):
    if fixed_baseline and method not in ("M1","M2","M3"):
        raise ValueError("Only the three reference policies have frozen actions")
    name="method_fast_window" if (method=="M2" or fixed_baseline) else "optimized_fast_"+method
    if prior_proposed:
        if method!="M4ramp14" or fixed_baseline:raise ValueError("Invalid before/after policy")
        name="coordinated_fast_window"
    if internal:
        if method not in ("M3","M4ramp14") or fixed_baseline or prior_proposed:raise ValueError("Invalid spectral controller replay")
        name="strict_M3_internal_dispatch" if method=="M3" else "proposed_internal_dispatch"
    if metered:
        if method!="M1" or fixed_baseline or internal or prior_proposed:raise ValueError("Conflicting source replay")
        name="reference_M1_causal_replay"
    if held:
        if method!="M1" or any((fixed_baseline,internal,prior_proposed,metered)):raise ValueError("Conflicting held-command replay")
        name="reference_M1_meter_memory"
    pinned=json.loads((CONFIG / "published_baseline_actions.json").read_text("utf8")) if fixed_baseline else {}
    stem="frozen_fast_" if fixed_baseline else "precision_fast_"
    levels_stem="frozen_levels_" if fixed_baseline else "integration_levels_"
    if prior_proposed:
        stem="prior_proposed_fast_";levels_stem="prior_proposed_levels_"
    if internal:
        stem="internal_fast_";levels_stem="internal_levels_"
    if metered:stem="source_fast_";levels_stem="source_levels_"
    if held:stem="held_fast_";levels_stem="held_levels_"
    z=np.load(OUT/(name+".npz"))
    old=pd.read_csv(OUT/(name+".csv")).query("method==@method")
    src=MeasuredCohort(method,168)
    fb=SpectrumFeedback(src)
    rows=[];precision=[];packed={"time":z["time"]};cached={}
    for percent in (25,50,100):
        prefix=f"{percent}_{method}_"
        wave=z[prefix+"load"];cmd=z[prefix+"battery"]
        if fixed_baseline:
            if any(action_hash(z[prefix+k])!=pinned[method][prefix+k] for k in ("load","battery")):
                raise ArithmeticError("An original baseline action was modified")
        fb.hardware.slew=4.*percent
        key=wave.tobytes()+cmd.tobytes()
        if key not in cached:
            hold=margin(src,wave,cmd)
            levels=[]
            for count in (32,64,128):
                metrics,record=replay_full(src,fb,method,wave,True,command=cmd,substeps=count)
                enabled=z["time"]>=2.
                metrics["pcc_ramp_P95_kW_s"]=np.percentile(abs(np.diff(record["pcc"][enabled]))/src.dt,95.)
                metrics["bus_max_deviation_pct"]=100.*abs(record["voltage"][enabled]).max()/VDC
                metrics["maximum_winding_RMS_A"]=record["winding"][enabled].max()
                metrics["minimum_return_singular_value"]=hold
                levels.append((count,metrics,record))
            cached[key]=levels
        levels=cached[key]
        prev=old[old.ramp_fraction==percent/100.].iloc[0].to_dict()
        for count,metric,_ in levels:
            precision.append(dict(method=method,ramp_fraction=percent/100.,substeps=count,
                pcc_sd_kW=metric["pcc_sd_kW"],bus_sd_V=metric["bus_sd_V"],winding_sd_A=metric["winding_sd_A"],
                pcc_change_kW=metric["pcc_sd_kW"]-prev["pcc_sd_kW"],
                bus_change_V=metric["bus_sd_V"]-prev["bus_sd_V"],winding_change_A=metric["winding_sd_A"]-prev["winding_sd_A"]))
            prev=metric
        count,metric,record=levels[-1]
        if not (np.array_equal(record["load"],wave) and np.array_equal(record["battery"],cmd)):
            raise ArithmeticError("Replay changed a frozen control input")
        guard=fb.hardware.guards(cmd)
        if guard.min()<-1e-6:raise ArithmeticError("Physical replay left the storage envelope")
        row=old[old.ramp_fraction==percent/100.].iloc[0].to_dict()
        row.update(metric);row.update(substeps=count,power_guard_kW=guard[:3].min(),slew_guard_kW_s=guard[3:6].min())
        row.update(storage_throughput_kWh=abs(cmd).sum()*src.dt/3600.,work_energy_difference_kWh=np.max(abs((wave-src.base).sum(0))*src.dt/3600.))
        rows.append(row)
        for field in ("load","battery","pcc","voltage","winding","decay"):
            packed[prefix+field]=record[field]
        print(method,percent,metric["pcc_sd_kW"],metric["bus_sd_V"],metric["winding_sd_A"],flush=True)
    pd.DataFrame(rows).to_csv(OUT/(stem+method+".csv"),index=False)
    pd.DataFrame(precision).to_csv(OUT/(levels_stem+method+".csv"),index=False)
    np.savez_compressed(OUT/(stem+method+".npz"),**packed)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("method");p.add_argument("--fixed-baseline",action="store_true");p.add_argument("--prior-proposed",action="store_true");p.add_argument("--internal",action="store_true");p.add_argument("--metered",action="store_true");p.add_argument("--held",action="store_true");opt=p.parse_args()
    with threadpool_limits(1):run(opt.method,opt.fixed_baseline,opt.prior_proposed,opt.internal,opt.metered,opt.held)
