"""Compare firm flexibility service contracts at equal jobs, protection, energy and ramp limits."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT, DT
from current_economic_recourse import storage_plan
from requalified_normal import standing_power,actual_power
from m4_dispatch_refinement import POLICY,SOURCE
from preventive_voltage_response import derive_floors
from commutation_losses import CellThermal,Curves
from thermal import rainflow,relative_range
from electrical import CELLS,R_WIND,flow_phi,BusModel


def physics(load, battery, model_curves):
    net=load-battery
    model=CellThermal(model_curves)
    moments=[model.advance(flow_phi(k*1000.),300.) for k in net]
    temperatures=np.array([m.temperature for m in moments])
    loss=np.array([CELLS*(m.losses.semiconductor.sum()+R_WIND@(m.losses.rms**2))/1000. for m in moments])
    damage=[]
    for series in temperatures.reshape(len(net),-1).T:
        cycles=rainflow(np.r_[38.,series])
        damage.append(np.dot(relative_range(cycles[:,0],cycles[:,1]),cycles[:,2]))
    decay=[BusModel(a*1000.,b*1000.).alpha for a,b in zip(load,battery)]
    return loss, temperatures, np.array(damage), min(decay)


def screen():
    day=dict(np.load(OUT/f"day_{POLICY}.npz"))
    chip=np.load(OUT/f"device_mission_{POLICY}.npz")
    reference=dict(np.load(OUT/f"day_{SOURCE}.npz"))
    ref_chip=np.load(OUT/f"device_mission_{SOURCE}.npz")
    standing=standing_power()
    inp=np.load(OUT/"day_input.npz")
    price=inp["price"]
    incumbent=actual_power(day,chip)
    initial=actual_power(reference,ref_chip)
    reserved,_=derive_floors(day,inp["inference"])
    peak=abs(day["load"]-day["battery"]).max()
    first_service=DT*np.maximum(standing-initial,0.).sum()
    total_variation=np.abs(np.diff(initial))
    loss=incumbent-(day["load"]-day["battery"]).sum(1)
    regular=np.percentile(total_variation,95)/32.
    cap=.875*total_variation.max()
    curves=Curves()
    thermal=chip["Tj"][:-1,1:].max(2)-38.
    weights=1.+thermal/np.maximum(thermal.mean(axis=0),.01)
    candidates=[]
    actions={}
    def meter(name,b,e,condition):
        accurate,temperatures,damage,decay=physics(day["load"],b,curves)
        p=(day["load"]-b).sum(1)+accurate
        power_bill=DT*price@p/1000.
        bill=power_bill+.012*DT*abs(b).sum()
        row=dict(candidate=name,status="replayed",cash_without_standby_service_USD=bill,
                 purchase_without_standby_USD=power_bill,delivered_kWh=DT*np.maximum(standing-p,0.).sum(),
                 current_A=abs(day["load"]-b).max()/.8,decay_s=decay,peak_C=temperatures.max(),
                 damage_x1e4=damage.sum()*10000.,worst_die_damage=damage.max(),
                 ramp_kW=np.percentile(abs(np.diff(p)),95),max_step=abs(np.diff(p)).max(),
                 throughput_kWh=DT*abs(b).sum(),contract_kWh=condition)
        actions[name]=(b.copy(),e.copy())
        candidates.append(row)
        print(name,*(round(row[k],5) for k in ("cash_without_standby_service_USD","delivered_kWh","current_A","peak_C","damage_x1e4","ramp_kW")),flush=True)
        return accurate,row
    _,base=meter("issued",day["battery"],day["energy"],0.)
    # The first contract is the author's existing physical service; the higher contracts
    # are multiples of that service. Select ordinary-step exceptions from issued
    # operation or ex ante hourly price boundaries, before running the candidate.
    indices=np.arange(len(incumbent)-1)
    slots=int(.05*len(indices))
    first=np.argsort(-total_variation,kind="stable")[:slots]
    price_order=sorted(indices,key=lambda j:(-abs(price[j+1]-price[j]),-total_variation[j],j))
    second=np.array(price_order[:slots],int)
    window=(standing>initial)
    for label,free in (("issued",first),("tariff",second)):
        for multiple in (1.,1.10,1.25):
            firm=multiple*first_service
            est=loss.copy()
            for correction in range(2):
                common=dict(max_grid_step=cap,ordinary_grid_step=regular,step_windows=free,
                            release_contract=(standing,window,firm))
                sol,msg=storage_plan(day["load"],price,dict(day,pg=initial),est,peak+1e-7,"cash",reserved,**common)
                name=f"{label}-{multiple:g}-cost-{correction+1}"
                if sol is None:
                    candidates.append(dict(candidate=name,status=msg,contract_kWh=firm))
                    break
                b,e,cost,_=sol
                est,_=meter(name,b,e,firm)
                # Re-use the measured cost envelope to select a lower-stress point
                # on its near-optimal face. The allowance is bounded by the issued cash.
                for fraction in (0.25,0.75):
                    budget=cost+fraction*max(0.,base["cash_without_standby_service_USD"]-cost)
                    smoothed,msg=storage_plan(day["load"],price,dict(day,pg=initial),est,peak+1e-7,"cash",reserved,
                                              thermal_weights=weights,cash_limit=budget,**common)
                    tname=f"{label}-{multiple:g}-thermal-{correction+1}-{fraction:g}"
                    if smoothed is not None:
                        meter(tname,smoothed[0],smoothed[1],firm)
                    else:
                        candidates.append(dict(candidate=tname,status=msg,contract_kWh=firm))
                if correction==0:
                    pd.DataFrame(candidates).to_csv(OUT/"m4_service_cost_trials.csv",index=False)
    # Assess with the same physical replay as the original day. Candidate selection
    # uses only the incumbent M4 schedule and the service contract.
    valid=[r for r in candidates if r["status"]=="replayed" and r["candidate"]!="issued" and
        r["delivered_kWh"]>=first_service-1.e-4 and r["cash_without_standby_service_USD"]<=base["cash_without_standby_service_USD"]+1e-6 and
        r["purchase_without_standby_USD"]<=base["purchase_without_standby_USD"]+1e-6 and
        r["current_A"]<=base["current_A"]+1e-6 and r["decay_s"]>=base["decay_s"]-1e-6 and
        r["peak_C"]<=base["peak_C"]+1e-6 and r["damage_x1e4"]<=base["damage_x1e4"]+1e-6 and
        r["ramp_kW"]<=base["ramp_kW"]+1e-6]
    best=min(valid,key=lambda x:(x["cash_without_standby_service_USD"],-x["delivered_kWh"])) if valid else base
    for row in candidates:row["admissible"]=row in valid or row is base;row["selected"]=row is best
    pd.DataFrame(candidates).to_csv(OUT/"m4_service_cost_trials.csv",index=False)
    b,e=actions[best["candidate"]]
    np.savez_compressed(OUT/"m4_service_contract_dispatch.npz",battery=b,energy=e)
    print("Selected",best["candidate"],flush=True)


if __name__=="__main__":
    with threadpool_limits(1):screen()
