"""R5/R6 conventional static task and storage dispatch. The old dynamic ablation is archived."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from dispatch import base,assignment,energy_dispatch,replay_day
from historical_daily_optimization import task_state
from commutation_losses import one_day
from r5_service_evidence import job_service

TAG="M3static"


def run():
    ctx=base();rows=[]
    for rep in range(3):
        start=perf_counter()
        plan=assignment(TAG,output_file=OUT/f"assign_{TAG}.npz",budget_s=24.)
        s,_=task_state(plan,ctx);t1=perf_counter()
        bat,e=energy_dispatch(s["load"],ctx[1]["price"],TAG);t2=perf_counter()
        # The nominal controller uses the common distribution feeder and external
        # meter. Internal eigenvalues and temperatures are written by the observer.
        from network import background,select_node
        # Common constant conversion estimate; detailed losses are available only
        # to the ex-post plant meter. The static planner cannot query chip losses.
        grid=(s["load"]-bat).sum(1)/.955
        t3=perf_counter();bg=background()
        from feeder_voltage_experiment import saturation
        from network import sweep
        node=select_node()[0];q=np.zeros(288)
        for _ in range(10):
            v=sweep(bg,grid,q,node)[0];sens=sweep(bg,grid,q+1.,node)[0]-v
            step=-((v-1)*sens).sum(1)/((sens**2).sum(1)+1.2e-9/.85)
            qq=saturation(grid,q+step,bg,node,1.04)
            if max(abs(qq-q))<.005:
                q=qq;break
            q=qq
        end=perf_counter()
        rows.append(dict(method="M3",repeat=rep,cohorts=len(plan),placement_s=t1-start,
            storage_s=t2-t1,meter_prediction_s=t3-t2,voltage_s=end-t3,optimization_s=end-start))
        if rep==0:
            issued=plan.copy()
            replay_day(TAG,plan,(bat,e),fixed_reactive=q,destination=OUT/f"day_{TAG}.npz")
            one_day(TAG)
        elif not np.array_equal(plan,issued):raise ArithmeticError("Static action changed between clock replicates")
    pd.DataFrame(rows).to_csv(OUT/"r5_static_clocks.csv",index=False)
    job_service("M4deadlineService","r5_policy",TAG)


def fast_static(src,output_prefix):
    from broadband_task_control import MeasuredCohort,StorageLimits,SampledGridBus,replay_full
    from electrical import BusModel
    from literature_risk_control import metered_action
    chamber=MeasuredCohort(src,168)
    model=BusModel(chamber.mean*1000.,chamber.base_battery*1000.)
    meter=SimpleNamespace(m=model,hardware=StorageLimits(chamber),plant=SampledGridBus(model,chamber.dt),norm_errors=[0.])
    # Generic aggregate meter available to a static scheduler; no port transfer matrix,
    # spectral weighting, shifting at 20 ms or recovery reservations enter the action.
    external=np.minimum(100.-chamber.base_battery,100.+chamber.base_battery).sum()
    command,_,_=metered_action(chamber,meter,external,400.,incremental=True)
    primary,record=replay_full(chamber,meter,"static dispatch with external feedback",chamber.base,True,command=command,substeps=128)
    check,_=replay_full(chamber,meter,"static dispatch with external feedback",chamber.base,True,command=command,substeps=64)
    np.savez_compressed(OUT/f"{output_prefix}_M3.npz",**record,time=(np.arange(chamber.n)+1)*chamber.dt)
    return dict(primary,**{"step_error_"+k:primary[k]-check[k] for k in ("pcc_sd_kW","bus_sd_V","winding_sd_A")})


if __name__=="__main__":
    with threadpool_limits(1):run()
