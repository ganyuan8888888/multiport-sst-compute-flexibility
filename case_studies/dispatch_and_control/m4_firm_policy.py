"""M4 joint bill and firm-service candidate, tested at the same nine hot-standby locations."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dispatch import base,replay_day
from historical_daily_optimization import task_state
from m4_prefault_starts import pack
from m4_dispatch_refinement import POLICY,SOURCE
from requalified_normal import actual_power,standing_power
from current_economic_recourse import storage_plan
from preventive_voltage_response import derive_floors,verify_endpoints
from commutation_losses import one_day
from mission_domain_trials import fault_missions
from m4_fault_recourse import balance_after_trip,masks_from
from m4_checkpoint_policy import issued_reservations
from standby_gang_predecessor import SLOTS
from inputs import OUT,DT

TAG="M4firmReserve"
# Round the previously metered 43.42 kWh surviving minimum up to 43.5 kWh
# for this candidate's reserve target.
RESERVE_FLOOR_KWH=43.5


def firm_dispatch(plan, incumbent, chip, original_power, standing, inputs):
    jobs,context,idle,active=inputs
    proposed=pack(jobs,plan,incumbent,context["inference"],context["price"],active,"bill",protected=SLOTS)
    state,service_fee=task_state(proposed,inputs)
    locked=np.array([i for slot in SLOTS for i in range(slot,slot+6)])
    for key in ("load","seats","pending"):
        if not np.allclose(state[key][locked],np.asarray(incumbent[key])[locked],atol=1e-8,rtol=0):
            raise ArithmeticError("Changed the workload during a declared contingency")
    return firm_banks(proposed,state,service_fee,incumbent,chip,original_power,standing,context)


def firm_banks(proposed,state,service_fee,incumbent,chip,original_power,standing,context):
    grid=actual_power(incumbent,chip)
    estimated_loss=grid-(incumbent["load"]-incumbent["battery"]).sum(1)
    firm_energy=DT*np.maximum(standing-original_power,0.).sum()
    steps=abs(np.diff(original_power))
    mask=np.argsort(-steps,kind="stable")[:int(.05*len(steps))]
    limit=np.max(abs(incumbent["load"]-incumbent["battery"]))+1e-6
    floor,hot=derive_floors(state,context["inference"])
    params=dict(max_grid_step=.875*steps.max(),ordinary_grid_step=np.percentile(steps,95)/32.,min_bank_kWh=RESERVE_FLOOR_KWH,
                step_windows=mask,release_contract=(standing,standing>original_power,firm_energy))
    data=dict(state,pg=original_power);price=context["price"]
    cash=DT*price@grid/1000.+.012*DT*abs(incumbent["battery"]).sum()+sum(incumbent["fees"][1:3])-service_fee
    ans,why=storage_plan(state["load"],price,data,estimated_loss,limit,"cash",floor,**params)
    if ans is None:return None,why
    heat=chip["Tj"][:-1,1:].max(axis=2)-38.
    weights=1.+heat/np.maximum(.01,heat.mean(axis=0))
    minimum=ans[2]
    candidate,why=storage_plan(state["load"],price,data,estimated_loss,limit,"cash",floor,thermal_weights=weights,
                     cash_limit=minimum+.25*max(0.,cash-minimum),**params)
    if candidate is None:return None,why
    return (proposed,candidate[0],candidate[1],hot),None


def issue():
    inc=dict(np.load(OUT/f"day_{POLICY}.npz")); chip=np.load(OUT/f"device_mission_{POLICY}.npz")
    original=actual_power(np.load(OUT/f"day_{SOURCE}.npz"),np.load(OUT/f"device_mission_{SOURCE}.npz"))
    plan=np.load(OUT/f"assign_{POLICY}.npz")["plan"];inputs=base()
    action,msg=firm_dispatch(plan,inc,chip,original,standing_power(),inputs)
    if action is None:raise ArithmeticError("Firm dispatch infeasible on this day: "+str(msg))
    return issue_action(action,TAG,"m4_firm",inputs)


def issue_action(action,tag,prefix,inputs):
    proposed,b,e,hot=action
    np.savez_compressed(OUT/f"assign_{tag}.npz",plan=proposed)
    day=replay_day("M4",proposed,(b,e),destination=OUT/f"day_{tag}.npz")
    day["recovery_energy_floor"]=RESERVE_FLOOR_KWH
    np.savez_compressed(OUT/f"day_{tag}.npz",**day)
    one_day(tag)
    checked=verify_endpoints(day,inputs[1]["inference"],b,e,hot)
    if (checked.recovery_slack.min()<0 or checked.winding_headroom_A.min()<0 or checked.phase_headroom_rad.min()<0
            or checked.decay_bound_s.min()<6 or checked.peak_junction_bound_C.max()>88):raise ArithmeticError("Firm schedule failed predecessor")
    checked.to_csv(OUT/f"{prefix}_endpoint_checks.csv",index=False)
    nine=masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")
    cases=fault_missions((tag,),f"{prefix}_fault_missions.csv",policy="M4",rack_masks=nine,
                         bank_policy=balance_after_trip,checkpoint_plan=issued_reservations)
    cases.assign(method="M4").to_csv(OUT/f"{prefix}_fault_cases.csv",index=False)
    return day,cases


if __name__=="__main__":
    with threadpool_limits(1):issue()
