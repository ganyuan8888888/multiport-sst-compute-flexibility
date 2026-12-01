"""Reissue and meter the four policies after bank optimization, at equal installed hot standby."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT,DT
from electrical import CELLS,R_WIND,flow_phi
from network import background,sweep
from rack_transfer import TransferEquipment
from feeder_voltage_experiment import saturation
from commutation_losses import CellThermal,Curves
from comparison_design import fast_result
from checkpoints import read_plan
from broadband_task_control import MeasuredCohort,SpectrumFeedback,replay_full
from matched_fast_optimizer import SampledOutput,actuator_basis,solve_coefficients

CASES={"M1":"M1","M2":"M2","M3":"M3thermalAllocation","M4":"M4thermalAllocation"}

def held_score(channel,wave,command,dt,track_band=False):
    # Causal sampled plant and AFE transfer for the current working point.
    # Candidate ranking uses the design model; the nonlinear plant is replayed after issue.
    excitation=np.fft.rfft(np.column_stack((wave,command)),axis=0)
    prediction=np.fft.irfft(np.einsum("foi,fi->fo",channel,excitation),n=len(wave),axis=0)
    active=prediction[(np.arange(len(wave))+1)*dt>=2.]
    score=dict(pcc_sd_kW=np.std(active[:,0]),bus_sd_V=np.sqrt(np.var(active[:,1:4],axis=0).mean()),
               winding_sd_A=np.sqrt(np.var(active[:,4:],axis=0).mean()))
    if track_band:
        from r5_recovery_feedback import band_energy
        score["grid_band_kW2s"]=band_energy(active[:,0],dt)
    return score


def fast(m,tag,percent=100,output_prefix="requalified_fast",remeasure=False,clock=None,use_held_design=False):
    from time import perf_counter
    started=perf_counter()
    if tag=="M3static":
        from r5_static_comparator import fast_static
        return fast_static(tag,output_prefix)
    old="M4ramp14" if m=="M4" else m
    if m in ("M1","M2") and remeasure:
        src=MeasuredCohort(tag,168)
        fb=SpectrumFeedback(src);fb.hardware.slew=4.*percent
        cmd_start=perf_counter()
        u=np.zeros_like(src.base)
        clock_parts={}
        decision_s=perf_counter()-cmd_start
        if m=="M1":
            from literature_risk_control import metered_action
            ledger="r5_request_native_M1_reserve.csv" if tag=="M1NativeRequest" else "reference_M1_reserve_mpc.csv"
            reserve_start=perf_counter()
            reserve=pd.read_csv(OUT/ledger).iloc[56].reserve_kW
            decision_s+=perf_counter()-reserve_start
            u,_,_=metered_action(src,fb,reserve,fb.hardware.slew,incremental=True,clock=clock_parts)
            decision_s+=clock_parts["terminal_feedback_s"]
        g,record=replay_full(src,fb,m,src.base,True,command=u,substeps=128)
        if clock is not None:
            clock.update(fast_design_s=decision_s,fast_check_s=perf_counter()-started-decision_s)
        np.savez_compressed(OUT/f"{output_prefix}_{m}.npz",**record,time=(np.arange(src.n)+1)*src.dt)
        return g
    if m in ("M1","M2"):
        values=pd.read_csv(OUT/(fast_result(old)+".csv")).query("ramp_fraction==@percent/100.0").iloc[0]
        return dict(values)
    prefix=f"{percent}_{old}_"
    output="" if percent==100 else f"_{percent}pct"
    src=MeasuredCohort(tag,168)
    fb=SpectrumFeedback(src);fb.hardware.slew=4.*percent
    if tag=="M4onlineService" or (remeasure and m in ("M3","M4")):
        wave,_,_=fb.optimize_timing(True)
        incumbent,_=fb.apply(np.fft.rfft(wave,axis=0)/src.n)
    else:
        with np.load(OUT/(fast_result(old)+".npz")) as oldwave:
            wave=oldwave[prefix+"load"];incumbent=oldwave[prefix+"battery"]
    if np.max(abs((wave-src.base).sum(0))*src.dt/3600.)>1e-7:raise ValueError("Different job service")
    plant=SampledOutput(fb)
    candidates={"previous":incumbent,"idle":np.zeros_like(wave)}
    guarded_design=False
    floors=None
    if use_held_design and m=="M4":
        from r5_recovery_feedback import candidates as recovery_commands,energy_margin,tracks_recovery
        guarded_design=tracks_recovery(tag)
    if guarded_design:
        reference=held_score(plant.channel,wave,incumbent,src.dt,track_band=True)
    for vscale,iscale in ((.005,.15),(.002,.08),(.001,.05)):
        adjusted=object.__new__(SampledOutput);adjusted.src=src
        h=plant.channel.copy();h[:,1:4]*=.1/vscale;h[:,4:]*=2./iscale;adjusted.channel=h
        z,basis=actuator_basis(adjusted,wave,False)
        anchor=np.fft.rfft(candidates["previous"],axis=0)/src.n
        basis=np.concatenate((basis,anchor[:,:,None]),axis=2)
        name=str((vscale,iscale))
        try:candidates[name]=solve_coefficients(src,fb.hardware,h,z,basis,False)[0]
        except ArithmeticError:continue
        if guarded_design:
            guarded,floors=recovery_commands(plant,fb.hardware,wave,{name:candidates[name]})
            candidates.update(guarded)
            if guarded:
                issued_command=next(iter(guarded.values()))
                score=held_score(plant.channel,wave,issued_command,src.dt,track_band=True)
                # The reserve-weighted projection has attained the zero lower
                # bound at all controlled DFT bins. Accept the first such feasible
                # design if internal RMS and finite-window band energy also pass.
                if (score["bus_sd_V"]<=reference["bus_sd_V"] and
                        score["winding_sd_A"]<=reference["winding_sd_A"] and
                        score["grid_band_kW2s"]<=reference["grid_band_kW2s"] and
                        energy_margin(fb.hardware.energy(issued_command),floors).min()>=0.):
                    break
    if guarded_design and floors is None:
        guarded,floors=recovery_commands(plant,fb.hardware,wave,candidates)
        candidates.update(guarded)
    scores={};records={}
    for name,cmd in candidates.items():
        if fb.hardware.guards(cmd).min() < -1e-6:continue
        if use_held_design:
            if floors is not None:
                reserve=energy_margin(fb.hardware.energy(cmd),floors).min()
                if reserve < -1.e-8:continue
            scores[name]=held_score(plant.channel,wave,cmd,src.dt,track_band=floors is not None)
            if floors is not None:scores[name]["survivor_energy_margin_kWh"]=reserve
        else:
            scores[name],records[name]=replay_full(src,fb,m,wave,True,command=cmd,substeps=128)
    ref=scores.get("previous",scores["idle"])
    feasible=[n for n,s in scores.items() if s["bus_sd_V"]<=ref["bus_sd_V"]+1e-10 and s["winding_sd_A"]<=ref["winding_sd_A"]+1e-10]
    criterion="grid_band_kW2s" if floors is not None else "pcc_sd_kW"
    key=min(feasible,key=lambda n:scores[n][criterion])
    issued=perf_counter()
    if use_held_design:
        score,records[key]=replay_full(src,fb,m,wave,True,command=candidates[key],substeps=128)
    else:
        score=scores[key]
    check,_=replay_full(src,fb,m,wave,True,command=candidates[key],substeps=64)
    if clock is not None:
        # Any forward evaluation used to choose a command is charged to its design.
        clock.update(fast_design_s=issued-started,fast_check_s=perf_counter()-issued)
    deltas={k:score[k]-check[k] for k in ("pcc_sd_kW","bus_sd_V","winding_sd_A")}
    pd.DataFrame([dict(candidate=n,selected=n==key,design_model="held transfer" if use_held_design else "nonlinear replay",**s) for n,s in scores.items()]).to_csv(OUT/f"{output_prefix}_candidates_{m}{output}.csv",index=False)
    np.savez_compressed(OUT/f"{output_prefix}_{m}{output}.npz",**records[key],time=(np.arange(src.n)+1)*src.dt)
    energy_delta=300.*sum(score["band_"+b+"_kW2"]-check["band_"+b+"_kW2"] for b in ("low","mid","high"))
    return dict(score,step_difference_band_kW2s=energy_delta,**{"step_error_"+k:v for k,v in deltas.items()})

def actual_power(day,chip):
    copper=(np.asarray(day["rms"])**2)@R_WIND
    return (day["load"]-day["battery"]).sum(1)+CELLS*(copper+chip["Pchip"].sum(axis=(1,2)))/1000.

def standing_power():
    load=np.load(OUT/"day_M1.npz")["load"]
    cell=CellThermal(Curves());pg=[]
    for power in load:
        state=cell.advance(flow_phi(1000.*power),300.)
        pg.append(power.sum()+CELLS*(np.dot(R_WIND,state.losses.rms**2)+state.losses.semiconductor.sum())/1000.)
    return np.asarray(pg)

def run(methods=None,output_prefix="requalified",clock_source="matched_full_online_clocks",reactive_policy=None,standby_counts=None,confirmed_work=None):
    if methods is None:
        methods=CASES
    fast_rows=[];macros=[];traces=[]
    base=standing_power();di=np.load(OUT/"day_input.npz")
    bg=background()
    lat=pd.read_parquet(OUT/"inference_requests.parquet")
    required=pd.read_csv(OUT/"jobs.csv").eval("nodes*duration").sum()
    for m,tag in methods.items():
        active_racks=9 if standby_counts is None else np.broadcast_to(standby_counts[m],(288,))
        reserve=active_racks*TransferEquipment().armed_standby_w/1000.
        baseline_reserve=reserve if standby_counts is None else 0.
        day=np.load(OUT/f"day_{tag}.npz");device=np.load(OUT/f"device_mission_{tag}.npz")
        # Explicitly reconstruct the reserved inference capacity from this realized placement.
        used=np.zeros_like(day["seats"])
        for job in read_plan(tag):used[job.start_slot:job.start_slot+job.duration,job.port]+=job.servers
        if not np.array_equal(day["seats"]-used,di["inference"]):raise ArithmeticError("Inference pool changed")
        p=actual_power(day,device)+reserve;node=int(day["node"])
        q=(saturation(p,day["q"].copy(),bg,node,1.04) if reactive_policy is None else
           reactive_policy(p,day["q"].copy(),bg,node))
        voltage,amps,_=sweep(bg,p,q,node)
        def enabled(x):
            v,i,_=sweep(bg,p,x,node)
            return (np.hypot(p,x)<=1250.*v[:,node-1]+1e-7)&(v.min(1)>=.95)&(v.max(1)<=1.05)&(i.max(1)<=300.)
        if not enabled(q).all():raise ValueError(m+" nominal issued Q cannot be delivered")
        lo=q.copy();hi=np.full(len(lo),1500.)
        for _ in range(30):
            mid=(lo+hi)*.5;ok=enabled(mid);lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
        ii=np.maximum(abs(day["load"]-day["battery"]).max(1)/.8,np.hypot(p,q)/(np.sqrt(3.)*12.66*voltage[:,node-1]))
        fees=day["fees"];energy=(p*di["price"]).sum()*DT/1000.
        physical_cost=energy+fees[1:4].sum()
        g=fast(m,tag,output_prefix=output_prefix+"_fast");g["method"]=m;fast_rows.append(g)
        clocks=pd.read_csv(OUT/(clock_source+".csv")).query("method==@m")
        completed=100.*day["saved"].sum()/required if confirmed_work is None else float(confirmed_work.loc[m])
        values=[physical_cost,energy,completed,lat.latency_s.quantile(.99),
            np.maximum(base+baseline_reserve-p,0.).sum()*DT,lo.max(),voltage[:,1:].min(),100.*abs(voltage[:,1:]-1.).max(),
            np.percentile(abs(np.diff(p)),95.),300.*sum(g[k] for k in ("band_low_kW2","band_mid_kW2","band_high_kW2")),
            ii.max(),day["alpha"].min(),device["Tj"].max(),1e4*device["damage_index"].sum(),1000.*clocks.optimization_s.quantile(.95)]
        if not np.isfinite(values).all():raise ArithmeticError("Incomplete issued performance")
        macros.append(dict(method=m,schedule=tag,armed_racks=float(np.mean(active_racks)),delay_USD=fees[1],migration_USD=fees[2],throughput_USD=fees[3],
            damage_proxy_USD=fees[4],**{f"metric_{k+1}":v for k,v in enumerate(values)}))
        traces.extend((m,t,p[t],q[t],lo[t],ii[t],voltage[t,1:].min(),voltage[t,1:].max(),(base+baseline_reserve)[t]) for t in range(len(p)))
        print(m,values,flush=True)
    pd.DataFrame(macros).to_csv(OUT/(output_prefix+"_normal_metrics.csv"),index=False)
    pd.DataFrame(fast_rows).to_csv(OUT/(output_prefix+"_fast_validation.csv"),index=False)
    pd.DataFrame(traces,columns="method slot grid_kW reactive_kvar q_upper_kvar peak_A min_pu max_pu standing_kW".split()).to_csv(OUT/(output_prefix+"_normal_slots.csv"),index=False)

def faults():
    from mission_domain_trials import fault_missions
    from paired_parameter_trials import method_trials
    a=pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9")
    masks={s:tuple(map(int,g.iloc[0])) for s,g in a.groupby("fault_slot")[["mask_A","mask_B","mask_C"]]}
    cases=[];missions=[];trials=[]
    for m in CASES:
        tag=CASES[m];filename=f"thermal_fault_mission_{m}.csv"
        cases.append(fault_missions([tag],filename,policy=m,rack_masks=masks).assign(method=m))
        missions.append(pd.read_csv(OUT/filename).assign(method=m))
        cols=pd.read_csv(OUT/"paired_device_fabric_trials.csv",nrows=0).columns
        perturbed=pd.DataFrame(method_trials(tag,policy=m,rack_masks=masks),columns=cols).assign(method=m,armed_racks=9)
        for k,c in enumerate("ABC"):perturbed["mask_"+c]=perturbed.slot.map(lambda s:masks[s][k])
        trials.append(perturbed)
    for data,expected,name in ((cases,72,"cases"),(missions,8640,"missions"),(trials,128,"device_fabric")):
        result=pd.concat(data,ignore_index=True)
        if len(result)!=expected or result.method.nunique()!=4:raise ArithmeticError("Incomplete common fault set")
        if name=="device_fabric":
            price=np.load(OUT/"day_input.npz")["price"]
            result["standby_USD"]=price[result.slot.to_numpy(int)]*9*TransferEquipment().armed_standby_w*DT/1e6
            result["normal_slot_USD"]+=result.standby_USD
            result["slot_plus_recovery_USD"]+=result.standby_USD
        if name=="cases":
            check=a.merge(result,on=["method","fault_slot","failed_port"],validate="one_to_one",suffixes=("_budget","_meter"))
            if len(check)!=72 or not np.allclose(check.final_debt_server_s_budget,check.final_debt_server_s_meter):
                raise ArithmeticError("Integrated fault paths disagree with independent event replays")
        result.to_csv(OUT/f"requalified_fault_{name}.csv",index=False)

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--faults",action="store_true")
    with threadpool_limits(1):
        if arg.parse_args().faults:faults()
        else:run()
