"""Carry each issued schedule's bank and thermal states into a common 14:05 outage.

The three levels and the fast interval are registered in revision_comparison_protocol.json.
The thermal solver uses 300-second setpoints before the fast interval and one-second
mean net powers during that interval. Winding and bus ripple are separately metered
at 20 ms. The 30-minute mission uses the actual byte-acknowledgement recovery engine.
"""
from study_paths import CONFIG
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import flow_phi,CELLS,R_WIND
from network import background,sweep
from commutation_losses import CellThermal,Curves
from feeder_voltage_experiment import voltage_feedback
from fabric import DirectedTopology
from checkpoints import normal
from rack_transfer import rack_loads,TransferEquipment,decide_fault
from standby_gang_predecessor import prospective_cost,select_mask
from task_recovery import PortRecovery
from mission_waves import MissionWaves
from broadband_task_control import MeasuredCohort,SpectrumFeedback
from task_synchrony_trials import shifted_cohort
from literature_risk_control import metered_action
from matched_fast_optimizer import SampledOutput
from r19a_paired_controllers import native_timing,proposed_action,realization
from requalified_normal import CASES

SLOT=168
TRIP=SLOT+1
HORIZON=6
EFF=np.sqrt(.85)


def fast_window(method,tag,level,reserve):
    src=MeasuredCohort(tag,SLOT)
    cell,jitter,correlation=shifted_cohort(src,MissionWaves(tag),level["within_gang_lag"])
    cell.mean=src.mean*level["per_server_power"]
    cell.initial_energy=src.initial_energy*level["battery_fraction"]
    cell.base_battery=src.base_battery*level["battery_fraction"]
    feedback=SpectrumFeedback(cell)
    bank=feedback.hardware
    bank.slew=100.
    bank.power=100.*level["battery_fraction"]
    bank.high=200.*level["battery_fraction"]
    if method=="M1":
        command,_,_=metered_action(cell,feedback,reserve*level["battery_fraction"],bank.slew,incremental=True)
        metric,record=realization(cell,feedback,method,cell.base,command,128)
    elif method=="M2":
        metric,record=realization(cell,feedback,method,cell.base,np.zeros_like(cell.base),128)
    else:
        wave,_,command=native_timing(cell,feedback)
        base=realization(cell,feedback,method,wave,command,128)
        _,(metric,record),_=proposed_action(cell,feedback,SampledOutput(feedback),wave,command,base)
    # Match the mean-load factor experiment in R19a. Lag changes the AC component
    # using the recorded per-server waveform, while the power factor sets its mean.
    if not np.isclose(cell.n*cell.dt,300.):raise ArithmeticError("Missing fast samples")
    metric.update(lag_rms_s=jitter,trace_correlation=correlation)
    return cell,metric,record


def physical_prefix(tag,level,cell,record):
    rack,activity,members,day=rack_loads(tag)
    factor=level["per_server_power"];fraction=level["battery_fraction"]
    rack=rack*factor
    op=dict(day,load=day["load"]*factor,battery=day["battery"]*fraction,
            energy=day["energy"]*fraction,Tj=np.zeros_like(day["Tj"]),
            bank_power_kW=100.*fraction,feeder_source_pu=level["feeder_pu"])
    if not np.allclose(rack.sum(2),op["load"]):raise ArithmeticError("Rack powers did not close")
    op["energy"][SLOT]=record["energy"][-1]
    # Continue from the fast meter and physically redispatch at either SOC limit.
    for k in range(TRIP,TRIP+HORIZON):
        before=op["energy"][k-1]
        power=np.clip(op["battery"][k],(before-200.*fraction)*12./EFF,before*12.*EFF)
        op["battery"][k]=power
        op["energy"][k]=before-np.where(power>=0,power/EFF,power*EFF)/12.
    heat=CellThermal(Curves());loss=np.zeros(TRIP+HORIZON)
    for k in range(len(loss)):
        if k==SLOT:
            signal=record["load"]+cell.mean-record["battery"]-cell.base_battery
            net=signal.reshape(300,-1,3).mean(axis=1)
            op["battery"][k]=cell.base_battery+record["battery"].mean(0)
        else:net=(op["load"][k]-op["battery"][k])[None,:]
        watts=[]
        for power in net:
            state=heat.advance(flow_phi(1000.*power),300./len(net))
            watts.append(CELLS*(R_WIND@(state.losses.rms**2)+state.losses.semiconductor.sum()))
        loss[k]=np.mean(watts)
        op["Tj"][k]=state.temperature.max(axis=1)
    n=len(loss);bg=background()[:n];node=int(day["node"])
    standby=level["armed_racks"]*TransferEquipment().armed_standby_w/1000.
    pg=(op["load"][:n]-op["battery"][:n]).sum(1)+loss/1000.+standby
    q=voltage_feedback(pg,day["q"][:n],bg,node,level["feeder_pu"])
    voltage,_,_=sweep(bg,pg,q,node,vsub=level["feeder_pu"])
    op.update(pg=pg,q=q,v=voltage)
    return (rack,activity,members,op)


def run():
    protocol=json.loads((CONFIG / "revision_comparison_protocol.json").read_text("utf8"))["combined_pressure"]
    reserve=pd.read_csv(OUT/"reference_M1_reserve_mpc.csv").set_index("slot15").loc[SLOT//3,"reserve_kW"]
    records=[];states=[]
    for level in protocol["levels"]:
        histories={};foundations={}
        for method,tag in CASES.items():
            cell,metric,wave=fast_window(method,tag,level,reserve)
            foundations[method]=physical_prefix(tag,level,cell,wave)
            op=foundations[method][-1]
            topology=DirectedTopology.cluster(uplink_gbps=200.*level["link_fraction"],
                                              checkpoint_gbps=80.*level["link_fraction"])
            histories[method]=normal(tag,save=False,topology=topology)
            states.append(dict(level=level["name"],method=method,**{k:v for k,v in level.items() if k!="name"},
                **metric,trip_slot=TRIP,fast_end_energy_kWh=sum(op["energy"][SLOT]),
                prefault_peak_junction_C=max(op["Tj"][SLOT]),prefault_min_voltage_pu=min(op["v"][SLOT,1:]),
                prefault_peak_winding_rms_A=wave["winding"].max(),prefault_feeder_import_kW=op["pg"][SLOT]))
            print(level["name"],method,"prefault measured",flush=True)
        bound=np.maximum.reduce([prospective_cost(TRIP,foundations[m],histories[m]) for m in CASES])
        budget=level["armed_racks"];mask=select_mask(bound,budget)
        if sum(bin(x).count("1") for x in mask)!=budget:raise ArithmeticError("Fault standby budget drifted")
        for method,tag in CASES.items():
            data=foundations[method]
            for port in range(3):
                _,route,circuit,_,_=decide_fault(method,TRIP,port,data,override=mask,arm_limit=budget)
                runner=PortRecovery(tag,port,TRIP,HORIZON,histories[method],link_scale=level["link_fraction"],
                                    wiring=(route,circuit,data[0]),operating_day=data[-1])
                result,_=runner.run()
                records.append(dict(result,method=method,level=level["name"],armed_racks=budget,
                                    mask_A=mask[0],mask_B=mask[1],mask_C=mask[2]))
    trials=pd.DataFrame(records);normal_states=pd.DataFrame(states)
    if len(trials)!=36 or trials.duplicated(["level","method","failed_port"]).any() or len(normal_states)!=12:
        raise ArithmeticError("Incomplete preregistered coupled pressure population")
    if (normal_states.groupby("level").method.nunique()!=4).any() or not np.isfinite(normal_states.pcc_sd_kW).all():
        raise ArithmeticError("Incomplete physical controller records")
    normal_states.to_csv(OUT/"combined_pressure_prefault.csv",index=False)
    trials.to_csv(OUT/"combined_pressure_recovery.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
