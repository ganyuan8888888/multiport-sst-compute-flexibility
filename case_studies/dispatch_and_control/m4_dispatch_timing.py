"""R5 timing on all 390 freely assigned jobs, from placement to issued bank and AC actions."""
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dispatch import base,assignment,energy_dispatch,replay_day
from historical_daily_optimization import task_state
from preventive_voltage_response import derive_floors
from inputs import OUT
from commutation_losses import CellThermal,Curves
from commutation_surrogate import LossSurface
from thermal_bank_dispatch import select_day
from m4_dispatch_refinement import design,SOURCE,regulate_voltage
from rack_transfer import TransferEquipment
from network import background
from m4_firm_policy import firm_dispatch
from requalified_normal import actual_power,standing_power


def run():
    inputs=base();jobs,context=inputs[:2]
    surface=LossSurface();price=context["price"]
    previous=np.load(OUT/f"assign_{SOURCE}.npz")["plan"]
    rows=[];firm_rows=[]
    standing=standing_power()
    with TemporaryDirectory(dir=OUT) as directory:
        work=Path(directory)
        for rep in range(3):
            t0=perf_counter()
            plan=assignment("M4",output_file=work/"plan.npz",budget_s=24.,
                starting_plan=previous,price_override=price,movable_jobs=set(range(len(jobs))))
            initial,_=task_state(plan,inputs);t1=perf_counter()
            floor,_=derive_floors(initial,context["inference"])
            b,e=energy_dispatch(initial["load"],price,"M4",survivor_floor=floor,min_bank_kWh=43.)
            day=replay_day("M4",plan,(b,e),destination=work/"initial.npz")
            choice,_,_=select_day("M4",day,price,context["inference"],surface)
            start=replay_day("M4",plan,(choice[1],choice[2]),destination=work/"incumbent.npz")
            model=CellThermal(Curves())
            trace=[model.advance(phase,300.) for phase in start["phase"]]
            chip=dict(Tj=np.array([v.temperature for v in trace]),
                      Pchip=np.array([v.losses.semiconductor for v in trace]))
            t2=perf_counter()
            bb,ee,_=design(start,chip,context,save=False,deployed=True)
            t3=perf_counter()
            final=replay_day("M4",plan,(bb,ee),destination=work/"issued.npz")
            regulate_voltage(final["pg"]+9*TransferEquipment().armed_standby_w/1000.,final["q"],background(),int(final["node"]))
            t4=perf_counter()
            if len(plan)!=390 or abs(final["saved"].sum()-np.dot(jobs.duration,jobs.nodes))>1e-8:
                raise ArithmeticError("Clocked dispatch must issue the entire job population")
            ledger=dict(method="M4",repeat=rep,cohorts=len(plan),placement_s=t1-t0,
                incumbent_preparation_s=t2-t1,bank_refinement_s=t3-t2,issue_and_voltage_s=t4-t3,
                optimization_s=t4-t0)
            rows.append(ledger)
            model=CellThermal(Curves());trace=[model.advance(phase,300.) for phase in final["phase"]]
            measured=dict(Tj=np.array([v.temperature for v in trace]),Pchip=np.array([v.losses.semiconductor for v in trace]))
            candidate,reason=firm_dispatch(plan,final,measured,actual_power(start,chip),standing,inputs)
            if candidate is not None:
                proposed,bp,ep,_=candidate
                protected=replay_day("M4",proposed,(bp,ep),destination=work/"firm.npz")
                regulate_voltage(protected["pg"]+9*TransferEquipment().armed_standby_w/1000.,protected["q"],background(),int(protected["node"]))
                if len(proposed)!=390 or abs(protected["saved"].sum()-np.dot(jobs.duration,jobs.nodes))>1e-8:
                    raise ArithmeticError("Firm dispatch lost job service")
            t5=perf_counter()
            firm_rows.append(dict(ledger,firm_increment_s=t5-t4,firm_action=candidate is not None,
                                  fallback_reason=reason,optimization_s=t5-t0))
            print("Complete run",rep,round(t4-t0,3),round(t5-t0,3),candidate is not None,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"m4_coupled_complete_clocks.csv",index=False)
    pd.DataFrame(firm_rows).to_csv(OUT/"m4_firm_complete_clocks.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):run()
