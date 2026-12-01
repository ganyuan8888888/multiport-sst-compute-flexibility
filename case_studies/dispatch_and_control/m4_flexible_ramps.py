"""M4 delivery and purchase when the optimizer may move its largest ramp intervals."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT,DT
from requalified_normal import actual_power,standing_power
from m4_service_frontier import physics
from m4_dispatch_refinement import POLICY,SOURCE
from preventive_voltage_response import derive_floors
from current_economic_recourse import storage_plan
from commutation_losses import Curves


def run():
    day=dict(np.load(OUT/f"day_{POLICY}.npz")); chip=np.load(OUT/f"device_mission_{POLICY}.npz")
    old=np.load(OUT/f"day_{SOURCE}.npz");original=actual_power(old,np.load(OUT/f"device_mission_{SOURCE}.npz"))
    power=actual_power(day,chip)
    standing=standing_power();inp=np.load(OUT/"day_input.npz");prices=inp["price"]
    reserve,_=derive_floors(day,inp["inference"]);start_loss=power-(day["load"]-day["battery"]).sum(1)
    current=abs(day["load"]-day["battery"]).max()
    allowance=int(.05*(len(power)-1));rank=lambda x:np.argsort(-abs(np.diff(x)),kind="stable")[:allowance]
    positions=np.unique(np.r_[rank(original),np.flatnonzero(np.diff(prices)!=0.),rank(standing)])
    service=DT*np.maximum(standing-original,0.).sum()
    slopes=abs(np.diff(original));bounds=dict(max_grid_step=.875*slopes.max(),ordinary_grid_step=np.quantile(slopes,.95)/32.)
    curves=Curves()
    temperature=chip["Tj"][:-1,1:].max(axis=2)-38.
    weights=1.+temperature/np.maximum(temperature.mean(axis=0),.01)
    cash=DT*power@prices/1000.+.012*DT*abs(day["battery"]).sum()
    rows=[];actions={}
    def meter(label,bat,en,slot_mask):
        loss,temp,damage,decay=physics(day["load"],bat,curves)
        pg=(day["load"]-bat).sum(1)+loss
        spend=DT*pg@prices/1000.
        row=dict(candidate=label,status="replayed",purchase_USD=spend,cash_USD=spend+.012*DT*abs(bat).sum(),
                 delivered_kWh=DT*np.maximum(standing-pg,0.).sum(),ramp_kW=np.percentile(abs(np.diff(pg)),95.),
                 maximum_step=abs(np.diff(pg)).max(),current_A=abs(day["load"]-bat).max()/.8,decay_s=decay,
                 peak_C=temp.max(),damage_x1e4=damage.sum()*1e4,worst_die_damage=damage.max(),
                 exceptional_slots=",".join(map(str,slot_mask)))
        actions[label]=(bat.copy(),en.copy());rows.append(row)
        print(label,round(row["cash_USD"],4),round(row["delivered_kWh"],2),round(row["ramp_kW"],4),flush=True)
        return loss
    meter("issued",day["battery"],day["energy"],rank(power))
    for label,fraction in (("original_service",1.),("ten_percent_additional",1.1)):
        target=service*fraction
        firm=dict(release_contract=(standing,standing>original,target))
        seed,msg=storage_plan(day["load"],prices,dict(day,pg=original),start_loss,current+1e-6,"cash",reserve,
                              selectable_steps=positions,search_seconds=45.,**firm,**bounds)
        if seed is None:
            rows.append(dict(candidate=label,status=msg));continue
        b,e,fee,proxy=seed;mask=rank(proxy)
        estimate=meter(label+" selection",b,e,mask)
        for k in range(2):
            ans,msg=storage_plan(day["load"],prices,dict(day,pg=original),estimate,current+1e-6,"cash",reserve,
                                 step_windows=mask,**firm,**bounds)
            if ans is None:
                rows.append(dict(candidate=label+f" cost{k}",status=msg));break
            b,e,fee,proxy=ans;estimate=meter(label+f" cost{k}",b,e,mask)
            # Reduce thermal movement using only the candidate's own economic
            # headroom with respect to the original net purchase and wear bill.
            for part in (.3,.8):
                trial,msg=storage_plan(day["load"],prices,dict(day,pg=original),estimate,current+1e-6,"cash",reserve,
                           step_windows=mask,thermal_weights=weights,cash_limit=fee+part*max(0.,cash-fee),**firm,**bounds)
                name=label+f" heat{k}-{part}"
                if trial is not None:meter(name,trial[0],trial[1],mask)
                else:rows.append(dict(candidate=name,status=msg))
        pd.DataFrame(rows).to_csv(OUT/"m4_dispatchable_ramp_trials.csv",index=False)
    base=rows[0]
    good=[r for r in rows[1:] if r["status"]=="replayed" and r["delivered_kWh"]>=service-1.e-4
          and all(r[k]<=base[k]+1e-6 for k in ("current_A","cash_USD","purchase_USD","peak_C","damage_x1e4","ramp_kW"))
          and r["decay_s"]>=base["decay_s"]-1e-6]
    best=min(good,key=lambda r:r["cash_USD"]) if good else base
    for r in rows:r["selected"]=r is best
    pd.DataFrame(rows).to_csv(OUT/"m4_dispatchable_ramp_trials.csv",index=False)
    cmd,en=actions[best["candidate"]]
    np.savez_compressed(OUT/"m4_dispatchable_ramp_action.npz",battery=cmd,energy=en)
    print("Selected",best["candidate"],flush=True)


if __name__=="__main__":
    with threadpool_limits(1):run()
