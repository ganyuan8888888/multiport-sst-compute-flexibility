"""Complete, single-thread online path with full-constraint certificates and causal day-end handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from commutation_losses import Curves
from m4_batched_surface import BatchLossSurface
from dispatch import assignment,base,energy_dispatch,replay_day
from historical_daily_optimization import task_state
from inputs import OUT
from m4_dispatch_refinement import SOURCE,design,regulate_voltage
from m4_firm_policy import firm_dispatch
from m4_online_thermal import predict
from preventive_voltage_response import derive_floors
from r5_deadline_dispatch import handoff
from rack_transfer import TransferEquipment
from requalified_normal import actual_power,standing_power
from thermal_bank_dispatch import select_day
from network import background,select_node
from checkpoints import read_plan


def run():
    inputs=base();jobs,ctx=inputs[:2];external=standing_power();price=ctx["price"]
    seed=np.load(OUT/f"assign_{SOURCE}.npz")["plan"]
    meta=read_plan(SOURCE);bg=background();node=select_node()[0]
    surface=BatchLossSurface();curves=Curves()
    # Load reusable generic numerical kernels: this one-point initialization
    # is independent of the day, schedule, tariff and all policy outcomes.
    t=perf_counter();predict(np.zeros((1,4)),curves);compile_s=perf_counter()-t
    rows=[]
    with TemporaryDirectory(dir=OUT) as temp:
        folder=Path(temp)
        for rep in range(3):
            begin=perf_counter()
            plan=assignment("M4",output_file=folder/"plan.npz",budget_s=24.,
                starting_plan=seed,price_override=price,movable_jobs=set(range(len(jobs))),certify_lp=True)
            gap=float(np.load(folder/"plan.npz")["solver_gap"])
            state,_=task_state(plan,inputs);t1=perf_counter()
            floor,_=derive_floors(state,ctx["inference"])
            b,e=energy_dispatch(state["load"],price,"M4",survivor_floor=floor,min_bank_kWh=43.)
            day=replay_day("M4",plan,(b,e),operating_only=True)
            choice,_,_=select_day("M4",day,price,ctx["inference"],surface)
            incumbent=replay_day("M4",plan,(choice[1],choice[2]),operating_only=True)
            chip=predict(incumbent["phase"],curves);t2=perf_counter()
            bb,ee,_=design(incumbent,chip,ctx,save=False,deployed=True,surface=surface,fallback_search=False)
            refined=replay_day("M4",plan,(bb,ee),operating_only=True)
            measured=predict(refined["phase"],curves);t3=perf_counter()
            action,reason=firm_dispatch(plan,refined,measured,actual_power(incumbent,chip),external,inputs)
            p,bf,ef=action[:3] if action is not None else (plan,bb,ee)
            delta,ledger=handoff(p,meta)
            t4=perf_counter()
            full=replay_day("M4",p,(bf,ef),destination=folder/"issue.npz",phase_adjustment=delta)
            q=regulate_voltage(actual_power(full,predict(full["phase"],curves))+9*TransferEquipment().armed_standby_w/1000.,
                               full["q"],bg,node)
            stop=perf_counter()
            slots=sum(j.servers*min(j.duration,j.checkpoint_slots*sum(s<=86400. for s in ledger.times[j.index])) for j in ledger.jobs)
            if len(p)!=390 or abs(full["saved"].sum()-np.dot(jobs.nodes,jobs.duration))>1e-8 or not np.isfinite(q).all():raise ArithmeticError("Incomplete action")
            rows.append(dict(method="M4",repeat=rep,cohorts=len(p),solver_gap=gap,placement_s=t1-begin,
                incumbent_preparation_s=t2-t1,bank_refinement_s=t3-t2,firm_and_handoff_s=t4-t3,
                issue_and_voltage_s=stop-t4,optimization_s=stop-begin,delivered_slots=slots,
                firm_action=action is not None,fallback_reason=reason,numeric_kernel_preparation_s=compile_s))
            if rep==0:
                np.savez_compressed(OUT/"m4_accelerated_issued_action.npz",plan=p,battery=bf,energy=ef,q=q,phase_adjustment=delta)
            print("M4",rep,round(stop-begin,4),slots,action is not None,flush=True)
    table=pd.DataFrame(rows);table.to_csv(OUT/"m4_deployed_clocks.csv",index=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):run()
