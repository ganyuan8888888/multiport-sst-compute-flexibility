"""Joint M4 job and storage recourse while locking service inside every declared outage window."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from m4_prefault_starts import pack,claims
from m4_service_frontier import physics
from m4_dispatch_refinement import POLICY,SOURCE
from m4_fault_recourse import masks_from
from m4_checkpoint_policy import issued_reservations
from inputs import OUT,DT
from dispatch import base,replay_day
from historical_daily_optimization import task_state
from requalified_normal import actual_power,standing_power
from current_economic_recourse import storage_plan
from preventive_voltage_response import derive_floors,verify_endpoints
from commutation_losses import Curves
from checkpoints import normal
from standby_gang_predecessor import SLOTS
from rack_transfer import rack_loads,decide_fault
from task_recovery import PortRecovery


def run():
    inputs=base();jobs,context,idle,active=inputs;price=context["price"]
    data=dict(np.load(OUT/f"day_{POLICY}.npz"));ref=np.load(OUT/f"day_{SOURCE}.npz")
    chip=np.load(OUT/f"device_mission_{POLICY}.npz")
    pg=actual_power(data,chip);reference=actual_power(ref,np.load(OUT/f"device_mission_{SOURCE}.npz"))
    standing=standing_power(); service=DT*np.maximum(standing-reference,0.).sum()
    plan=np.load(OUT/f"assign_{POLICY}.npz")["plan"];history=normal(POLICY,save=False)
    spread=abs(np.diff(reference));cap=.875*spread.max();regular=np.percentile(spread,95)/32.
    size=int(.05*len(spread));free=np.argsort(-spread,kind="stable")[:size]
    weights=chip["Tj"][:-1,1:].max(2)-38.;weights=1+weights/np.maximum(.01,weights.mean(0))
    curves=Curves(); reports=[]; events=[];actions={}
    masks=masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")
    for mode in ("bill","network"):
        proposed=pack(jobs,plan,data,context["inference"],price,active,mode,protected=SLOTS)
        tag="M4protected"+mode.capitalize()
        np.savez_compressed(OUT/f"assign_{tag}.npz",plan=proposed)
        day,fee=task_state(proposed,inputs);load=day["load"]
        # The shared outage contract fixes the originally committed jobs in
        # the six half-hour windows before knowing which of three ports will trip.
        srows=np.array([i for s in SLOTS for i in range(s,s+6)])
        for k in ("load","seats","pending"):
            if not np.allclose(data[k][srows],day[k][srows],rtol=0,atol=1e-8):raise ArithmeticError("Protection-window service changed")
        floor,heat=derive_floors(day,context["inference"]);tag_history=normal(tag,save=False)
        shortfall=0.
        for slot in SLOTS:
            for port in range(3):
                prev=claims(history[2],slot*300.,port);new=claims(tag_history[2],slot*300.,port)
                for j,(target,work) in prev.items():
                    later=new.get(j,(0.,0.));shortfall+=max(0.,target-later[0])+max(0.,work-later[1])
        # Preserve the nominal site ramp ceiling, normal port-current envelope,
        # passed electrical ratings and activation obligations of the issued case.
        for requested in (0.,service):
            est=pg-(data["load"]-data["battery"]).sum(1)
            for step in (0,1):
                contract={} if not requested else dict(release_contract=(standing,standing>reference,requested))
                kwargs=dict(step_windows=free,ordinary_grid_step=regular,max_grid_step=cap,**contract)
                full=storage_plan(load,price,dict(day,pg=reference),est,abs(data["load"]-data["battery"]).max()+1e-6,"cash",floor,**kwargs)
                name=f"{mode} {requested:.2f} iteration {step+1}"
                if full[0] is None:
                    reports.append(dict(variant=name,status=full[1]));break
                b,e,minimum,_=full[0]
                ceiling=np.dot(price,pg)*DT/1000.+.012*DT*abs(data["battery"]).sum()+sum(data["fees"][1:3])-fee
                variants=[("cash",b,e)]
                for part in (.25,.75):
                    ans,msg=storage_plan(load,price,dict(day,pg=reference),est,abs(data["load"]-data["battery"]).max()+1e-6,"cash",floor,
                        cash_limit=minimum+part*max(0.,ceiling-minimum),thermal_weights=weights,**kwargs)
                    if ans is not None:variants.append((f"thermal-{part:g}",*ans[:2]))
                for goal,b,e in variants:
                    label=name+" "+goal
                    loss,tj,dam,alpha=physics(load,b,curves);power=(load-b).sum(1)+loss;pay=DT*power@price/1000.
                    if goal=="cash":est=loss
                    row=dict(variant=label,status="replayed",changed_starts=int((proposed[:,2]!=plan[:,2]).sum()),
                        cost_without_standby_USD=pay+fee+.012*DT*abs(b).sum(),purchase_without_standby_USD=pay,
                        delivered_kWh=DT*np.maximum(standing-power,0.).sum(),ramp_kW=np.percentile(abs(np.diff(power)),95),
                        peak_C=tj.max(),damage_x1e4=1e4*dam.sum(),current_A=np.max(abs(load-b))/.8,decay_s=alpha,promised_work_shortfall=shortfall)
                    reports.append(row);actions[label]=(tag,proposed.copy(),b.copy(),e.copy(),heat.copy())
                    print(label,round(row["cost_without_standby_USD"],3),round(row["delivered_kWh"],2),round(row["ramp_kW"],4),flush=True)
        pd.DataFrame(reports).to_csv(OUT/"m4_protected_dispatch_trials.csv",index=False)
    old=pd.read_csv(OUT/"m4_retiming_trials.csv").query("variant=='issued'").iloc[0]
    # Independent electrical and durability screen. Keep both the preceding
    # improvement in current and the original service target as a minimum.
    for r in reports:
        r["admitted"]=(r["status"]=="replayed" and r["promised_work_shortfall"]<=1e-8 and r["delivered_kWh"]>=service-1e-5
              and r["cost_without_standby_USD"]<=old.bill_without_standby_USD+1e-6 and r["purchase_without_standby_USD"]<=old.purchase_without_standby_USD+1e-6
              and r["ramp_kW"]<=old.ramp_kW+1e-6 and r["current_A"]<=old.current_A+2e-6 and
              r["peak_C"]<=old.peak_C+1e-6 and r["damage_x1e4"]<=old.damage_x1e4+1e-6 and r["decay_s"]>=old.decay_s-1e-6)
    # Replay outage recovery for the lowest measured-cost thermally smoothed
    # candidate of each placement, including alternatives excluded on a normal metric.
    for mode in ("bill","network"):
        eligible=[r for r in reports if r["status"]=="replayed" and r["variant"].startswith(mode+" ") and "thermal" in r["variant"]]
        if not eligible:continue
        selected=min(eligible,key=lambda r:(not r["admitted"],r["cost_without_standby_USD"]))
        tag,prop,b,e,heat=actions[selected["variant"]]
        day=replay_day("M4",prop,(b,e),destination=OUT/f"day_{tag}.npz")
        cert=verify_endpoints(day,context["inference"],b,e,heat)
        selected["min_recovery_slack"]=cert.recovery_slack.min()
        selected["min_winding_headroom_A"]=cert.winding_headroom_A.min()
        hist=normal(tag,save=False);foundation=rack_loads(tag)
        for slot in SLOTS:
            for port in range(3):
                _,route,held,_,_=decide_fault("M4",slot,port,foundation,override=masks[slot])
                event=PortRecovery(tag,port,slot,6,hist,wiring=(route,held,foundation[0]),checkpoint_reservation=issued_reservations(hist,slot,port)).run()[0]
                events.append(dict(event,variant=selected["variant"]))
    pd.DataFrame(reports).to_csv(OUT/"m4_protected_dispatch_trials.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"m4_protected_dispatch_events.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):run()
