"""Native R5 controls with metered inference, fixed executed intervals and audited clock scopes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dispatch import assignment,base,energy_dispatch
from electrical import electrical_input
from feeder_voltage_experiment import saturation
from historical_daily_optimization import task_state,grid_control
from inputs import OUT
from literature_risk_control import solve_risk_reserve
from m4_batched_surface import BatchLossSurface
from network import background,select_node,sweep
from r5_causal_bank_control import UPDATE
from r5_request_load import metered_cases
from r5_routed_dispatch import issue,settle,common_standing,standby,voltage
from requalified_normal import actual_power
from thermal_bank_dispatch import select_day

NATIVE={m:m+"NativeRequest" for m in ("M1","M2","M3")}


def bank_stage(m,state,inputs,surface,ramps,observed,issued=None):
    ctx=inputs[1];seats=ctx["inference"];price=ctx["price"]
    duty=np.broadcast_to(np.where(np.arange(288)%24<12,1.,.5)[:,None],(288,3)).copy()
    if observed is not None:
        if observed.shape!=(UPDATE,3):raise ValueError("Future demand passed to an update")
        duty[:UPDATE]=observed;duty[UPDATE:]=np.tile(observed,(11,1))
    load=state["load"]+.86*seats*inputs[3]*(duty-1.)
    floor=28.;lim=target=risk=None
    frozen=None if issued is None else issued[0][:UPDATE]
    if m=="M1":
        prefix=None if issued is None else issued[2].iloc[:UPDATE//3]
        obs=None if issued is None else (issued[1][UPDATE-1].sum(),(load[UPDATE-1]-frozen[-1]).sum())
        risk=solve_risk_reserve(dict(load=load),ramps,price,prefix,obs)
        lim=100.-np.repeat(risk.reserve_kW.to_numpy(),3)/3.
        target=np.repeat((risk.discharge_kW-risk.charge_kW).to_numpy(),3)
    b,e=energy_dispatch(load,price,m,lim,None,target,floor,committed_battery=frozen)
    if m=="M3":
        pg=(load-b).sum(1)+np.array([sum(electrical_input(row*1000.)[2])/1000. for row in load-b])
        picked,_,_=select_day(m,dict(state,load=load,battery=b,energy=e,pg=pg),price,seats,surface,committed_battery=frozen)
        b,e=picked[1:3]
    return b,e,risk


def controls(m,inputs,folder,surface,ramps,observed,budget_s=24.):
    begin=perf_counter()
    seed=np.load(OUT/f"assign_{m}.npz")["plan"]
    plan=assignment(m,output_file=Path(folder)/("plan_"+m+".npz"),budget_s=budget_s,
                    starting_plan=seed,price_override=inputs[1]["price"],movable_jobs=set(range(len(seed))))
    state,_=task_state(plan,inputs);t1=perf_counter()
    first=bank_stage(m,state,inputs,surface,ramps,None)
    t2=perf_counter()
    b,e,risk=bank_stage(m,state,inputs,surface,ramps,observed,first)
    if not np.allclose(e[:UPDATE],first[1][:UPDATE],rtol=0,atol=1e-6):
        raise ArithmeticError("Already issued native commitments changed")
    t3=perf_counter()
    return plan,b,e,risk,dict(placement_s=t1-begin,initial_bank_s=t2-t1,intraday_bank_s=t3-t2)


def generate():
    inputs=base();cases=metered_cases();duty,p99=cases["fixed"]
    surface=BatchLossSurface();bg=background();node=select_node()[0]
    ramps=np.load(OUT/"reference_M1_training_scenarios.npz")["ramps"]
    reference=common_standing();rows=[];all_slots=[]
    with TemporaryDirectory(dir=OUT) as tmp:
        for m,tag in NATIVE.items():
            plan,b,e,risk,_=controls(m,inputs,tmp,surface,ramps,duty[:UPDATE].copy())
            if risk is not None:risk.to_csv(OUT/"r5_request_native_M1_reserve.csv",index=False)
            issue(m,tag,plan,(b,e),duty,np.zeros(288),None,"fixed")
            day=dict(np.load(OUT/f"day_{tag}.npz"))
            chip=np.load(OUT/f"device_mission_{tag}.npz")
            p=actual_power(day,chip)+standby(m,day)
            q,_,_=grid_control(p,bg,bg,node)
            day["q"]=q;day["v"],day["iline"],_=sweep(bg,p,q,node)
            np.savez_compressed(OUT/f"day_{tag}.npz",**day)
            row,slots=settle(m,tag,reference,p99)
            rows.append(row);all_slots.append(slots)
    pd.DataFrame(rows).to_csv(OUT/"r5_request_native_metrics.csv",index=False)
    pd.concat(all_slots,ignore_index=True).to_csv(OUT/"r5_request_native_slots.csv",index=False)
    print(pd.DataFrame(rows)[["method","metric_1","metric_2","metric_9","metric_11"]].to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):generate()
