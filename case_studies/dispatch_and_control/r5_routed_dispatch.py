"""R5/R6 replay with the same reservation, duty meter and event trace across policies."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import read_plan
from commutation_losses import Curves,one_day
from dispatch import base,replay_day
from electrical import electrical_input
from feeder_voltage_experiment import saturation
from inputs import DT,OUT
from m4_online_thermal import predict
from network import background,sweep
from r5_deadline_dispatch import handoff
from r5_policy_meter import POLICIES
from r5_request_load import metered_cases
from rack_transfer import TransferEquipment
from requalified_normal import actual_power

TAGS={k:k+"RequestMeter" for k in POLICIES}
FIXED="M4FixedRequestMeter"
PREFIX="r5_request"


def source(method):
    tag=POLICIES[method]
    with np.load(OUT/f"day_{tag}.npz") as archive:
        day=dict(archive)
    with np.load(OUT/f"assign_{tag}.npz") as archive:
        plan=archive["plan"]
    delta=handoff(plan,read_plan(tag))[0] if method=="M4" else None
    return plan,day,delta


def standby(method,day):
    if method=="M1":
        racks=12*(day["load"].sum(1)>.85*1250)
    else:
        racks=9 if method=="M4" else 0
    return racks*TransferEquipment().armed_standby_w/1000.


def voltage(p,bg,node,fast=False):
    # Independent per-slot minimax AC voltage control with actual AFE current,
    # terminal voltage and feeder ampacity observed for that slot only.
    lo=saturation(p,np.full(len(p),-1600.),bg,node,1.04)
    hi=saturation(p,np.full(len(p),1600.),bg,node,1.04)
    if fast:
        def deviation(q):
            v=sweep(bg,p,q,node)[0][:,1:]
            return v.min(1)+v.max(1)-2.
        low=deviation(lo);high=deviation(hi)
        q=np.where(low>=0.,lo,hi)
        live=(low<0.) & (high>0.)
        for _ in range(36):
            if not live.any():break
            # Keep a bracket through a change of limiting bus. Use a bisection
            # when the interpolated step fails to reduce the voltage residual.
            span=hi-lo
            where=np.clip(-low/np.maximum(high-low,1.e-15),0.,1.)
            mid=np.where(live,lo+where*span,q)
            residual=deviation(mid)
            stalled=live & (abs(residual)>.8*np.minimum(abs(low),abs(high)))
            if stalled.any():
                mid[stalled]=.5*(lo[stalled]+hi[stalled]);residual=deviation(mid)
            q=np.where(live,mid,q)
            lo=np.where(live & (residual<0.),mid,lo);low=np.where(live & (residual<0.),residual,low)
            hi=np.where(live & (residual>=0.),mid,hi);high=np.where(live & (residual>=0.),residual,high)
            live &= (abs(residual)>1e-12) & (hi-lo>1e-6)
        if live.any():raise ArithmeticError("AC comfort-equilibrium solve did not close its bracket")
        if np.any(sweep(bg,p,q,node)[1].max(1)>300.):raise ArithmeticError("Inadmissible feeder current")
        return q
    for _ in range(26):
        mid=(lo+hi)/2
        v=sweep(bg,p,mid,node)[0][:,1:]
        need=1-v.min(1)>v.max(1)-1
        lo=np.where(need,mid,lo);hi=np.where(need,hi,mid)
    q=(lo+hi)/2;v,i,_=sweep(bg,p,q,node)
    if np.any(i.max(1)>300.):
        raise ArithmeticError("Voltage target exceeds the line limit")
    return q


def issue(method,tag,plan,banks,duty,reactive,delta,route,adjust_q=False,fast_voltage=False):
    with np.load(OUT/"day_input.npz") as input_data:
        seats=input_data["inference"]
    if duty.shape!=seats.shape:
        raise ValueError("Pool service must cover all decision intervals")
    np.savez_compressed(OUT/f"assign_{tag}.npz",plan=plan,deadline_tail=method=="M4")
    dest=OUT/f"day_{tag}.npz"
    day=replay_day(method,plan,banks,fixed_reactive=reactive,destination=dest,
                   phase_adjustment=delta,inference_busy=duty)
    day["inference_route"]=route
    if method=="M4":
        day["recovery_energy_floor"]=43.5
    if adjust_q:
        power=actual_power(day,predict(np.asarray(day["phase"]),Curves()))+standby(method,day)
        day["q"]=voltage(power,background(),int(day["node"]),fast=fast_voltage)
        day["v"],day["iline"],_=sweep(background(),power,day["q"],int(day["node"]))
    np.savez_compressed(dest,**day)
    one_day(tag)


def common_standing():
    # Same reference training schedule and fixed inference router, no battery service.
    load=np.load(OUT/f"day_{TAGS['M1']}.npz")["load"]
    values=[electrical_input(1000.*row) for row in load]
    phase,rms,_=zip(*values)
    chip=predict(np.asarray(phase),Curves())
    day=dict(load=load,rms=rms,battery=np.zeros_like(load))
    return actual_power(day,chip)


def settle(method,tag,reference,p99):
    with np.load(OUT/f"day_{tag}.npz") as packet,np.load(OUT/f"device_mission_{tag}.npz") as model:
        day=dict(packet);device=dict(model)
    bg=background();node=int(day["node"]);price=np.load(OUT/"day_input.npz")["price"]
    p=actual_power(day,device)+standby(method,day)
    q=saturation(p,day["q"].copy(),bg,node,1.04)
    volts,amps,_=sweep(bg,p,q,node)
    def feasible(candidate):
        v,i,_=sweep(bg,p,candidate,node)
        return (np.hypot(p,candidate)<=1250.*v[:,node-1]+1e-7)&(v.min(1)>=.95)&(v.max(1)<=1.05)&(i.max(1)<=300.)
    if not feasible(q).all():
        raise ArithmeticError(f"{method} issued inadmissible Q")
    lo=q.copy();hi=np.full(len(lo),1500.)
    for _ in range(32):
        mid=(lo+hi)/2;ok=feasible(mid);lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    dc=np.abs(day["load"]-day["battery"]).max(axis=1)/.8
    current=np.maximum(dc,np.hypot(p,q)/(np.sqrt(3.)*12.66*volts[:,node-1]))
    purchase=p@price*DT/1000.
    fees=day["fees"]
    values=dict(method=method,schedule=tag,route=str(day["inference_route"]),metric_1=purchase+sum(fees[1:4]),
        metric_2=purchase,metric_4=p99,metric_5=DT*np.maximum(reference-p,0.).sum(),metric_6=lo.max(),
        metric_7=volts[:,1:].min(),metric_8=100*abs(volts[:,1:]-1.).max(),
        metric_9=np.percentile(abs(np.diff(p)),95.),metric_11=current.max(),metric_12=np.min(day["alpha"]),
        metric_13=device["Tj"].max(),metric_14=1e4*device["damage_index"].sum(),
        delay_USD=fees[1],migration_USD=fees[2],throughput_USD=fees[3],
        station_kWh=DT*p.sum(),bank_kWh=DT*abs(day["battery"]).sum(),
        junction_slot=int(np.argmax(device["Tj"])//16),node_min_slot=int(np.argmin(volts[:,1:])//(volts.shape[1]-1)))
    slots=pd.DataFrame(dict(method=method,schedule=tag,slot=np.arange(len(p)),grid_kW=p,issued_kvar=q,
        q_upper_kvar=lo,current_A=current,min_pu=volts[:,1:].min(1),max_pu=volts[:,1:].max(1),reference_kW=reference))
    return values,slots


def baseline():
    actual=metered_cases()
    variants=[(m,t,"routed" if m=="M4" else "fixed") for m,t in TAGS.items()]
    variants.append(("M4",FIXED,"fixed"))
    for method,tag,route in variants:
        plan,day,delta=source(method)
        issue(method,tag,plan,(day["battery"],day["energy"]),actual[route][0],day["q"],delta,route)
    standing=common_standing();rows=[];all_slots=[]
    for method,tag,route in variants:
        row,slots=settle(method,tag,standing,actual[route][1])
        rows.append(row);all_slots.append(slots)
    pd.DataFrame(rows).to_csv(OUT/f"{PREFIX}_iterations.csv",index=False)
    pd.concat(all_slots,ignore_index=True).to_csv(OUT/f"{PREFIX}_slots.csv",index=False)
    print(pd.DataFrame(rows)[["schedule","metric_1","metric_2","metric_4","metric_5","metric_9","metric_13"]].to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        baseline()
