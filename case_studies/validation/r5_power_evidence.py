"""Diagnose R5 delivered P, the binding Q limit and the AC voltage extremes."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from commutation_losses import Curves
from current_economic_recourse import storage_plan
from inputs import DT,OUT
from m4_dispatch_refinement import POLICY,SOURCE
from m4_firm_policy import TAG
from m4_service_frontier import physics
from network import background,sweep
from preventive_voltage_response import derive_floors
from requalified_normal import CASES,actual_power,standing_power


def voltage():
    published=pd.concat([pd.read_csv(OUT/"requalified_normal_slots.csv").query("method!='M4'"),
                         pd.read_csv(OUT/"m4_firm_normal_slots.csv")],ignore_index=True)
    bg=background();rows=[]
    for m,tag in dict(CASES,M4=TAG).items():
        s=published[published.method==m].sort_values("slot")
        p=s.grid_kW.to_numpy();q=s.reactive_kvar.to_numpy();cap=s.q_upper_kvar.to_numpy()
        if len(p)!=288:raise ArithmeticError("A daily slot is missing")
        node=int(np.load(OUT/f"day_{tag}.npz")["node"])
        v,_,_=sweep(bg,p,q,node);w,ii,_=sweep(bg,p,cap,node)
        converter=1250*w[:,node-1]-np.hypot(p,cap)
        at=np.unravel_index(np.argmin(v[:,1:]),v[:,1:].shape)
        worst=np.unravel_index(np.argmax(abs(v[:,1:]-1)),v[:,1:].shape)
        idx=int(np.argmax(cap))
        rows.append(dict(method=m,converter_binding_slots=int(np.sum(abs(converter)<1e-4)),
                         slots=len(p),q_peak_kvar=cap[idx],peak_slot=idx,
                         converter_slack_at_peak_kVA=converter[idx],
                         branch_slack_at_peak_A=300.-ii[idx].max(),low_voltage_slack_at_peak_pu=w[idx].min()-.95,
                         high_voltage_slack_at_peak_pu=1.05-w[idx].max(),
                         lowest_bus=at[1]+2,lowest_slot=at[0],minimum_voltage_pu=v[at[0],at[1]+1],
                         max_dev_bus=worst[1]+2,max_dev_slot=worst[0],
                         max_dev_percent=100*abs(v[worst[0],worst[1]+1]-1),hardware_upper_kvar=1250*1.05))
    pd.DataFrame(rows).to_csv(OUT/"r5_voltage_active_constraints.csv",index=False)
    print(pd.DataFrame(rows)[["method","converter_binding_slots","q_peak_kvar","lowest_bus","max_dev_bus"]].to_string(index=False),flush=True)


def flexibility():
    day=np.load(OUT/f"day_{TAG}.npz"); chip=np.load(OUT/f"device_mission_{TAG}.npz")
    previous=np.load(OUT/f"day_{POLICY}.npz")
    source=actual_power(np.load(OUT/f"day_{SOURCE}.npz"),np.load(OUT/f"device_mission_{SOURCE}.npz"))
    original=actual_power(day,chip);standing=standing_power()
    design=np.load(OUT/"day_input.npz");price=design["price"];floor,_=derive_floors(day,design["inference"])
    ref=dict(day,pg=source); loss=original-(day["load"]-day["battery"]).sum(1)
    signed_set=standing>source
    contract=(standing,signed_set,0.)
    start_step=np.abs(np.diff(source)); big=np.argsort(-start_step,kind="stable")[:int(.05*len(start_step))]
    ordinary=np.percentile(start_step,95)/32.; largest=.875*start_step.max()
    current=np.max(abs(previous["load"]-previous["battery"]))+1e-6
    specs=(("formal_limits",current,dict(step_windows=big,ordinary_grid_step=ordinary,max_grid_step=largest)),
           ("common_daily_variation",current,dict(ramp_contract=False)),
           ("nameplate_with_formal_ramp",450.,dict(step_windows=big,ordinary_grid_step=ordinary,max_grid_step=largest)),
           ("nameplate_and_daily_variation",450.,dict(ramp_contract=False)))
    records=[]
    for label,cap,kw in specs:
        solution,msg=storage_plan(day["load"],price,ref,loss,cap,"release",floor,min_bank_kWh=43.5,release_contract=contract,**kw)
        row=dict(contract=label,status="replayed" if solution is not None else msg)
        if solution is not None:
            b,e,_,_=solution;physical,temp,damage,decay=physics(day["load"],b,Curves())
            power=(day["load"]-b).sum(1)+physical
            row.update(delivered_kWh=DT*np.maximum(standing-power,0.).sum(),signed_in_requested_windows_kWh=DT*(standing-power)[signed_set].sum(),
                       peak_current_A=np.max(np.abs(day["load"]-b))/.8,ramp_kW=np.percentile(abs(np.diff(power)),95),
                       purchase_without_standby_USD=DT*power@price/1000.,min_bank_kWh=e.min(),decay_s=decay,
                       peak_C=temp.max(),damage_x1e4=damage.sum()*1e4)
            np.savez_compressed(OUT/f"r5_release_{label}_banks.npz",battery=b,energy=e)
        records.append(row);print(row,flush=True)
    pd.DataFrame(records).to_csv(OUT/"r5_max_release_trials.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        voltage()
        flexibility()
