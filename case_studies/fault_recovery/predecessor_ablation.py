"""Identical integer normal-operation model, toggling only the fault successor cuts."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from certified_job_dispatch import GangCatalog,RecoveryOracle,solve_master,physical_replay
from inputs import OUT

def run():
    cells=pd.read_csv(OUT/"robust_admission_cells.csv")
    ref=dict(np.load(OUT/"day_M4.npz"))
    original=np.load(OUT/"assign_M4.npz")["plan"]
    catalog=GangCatalog(original)
    checks=[]
    rows=[]
    for method,active in (("M3",False),("M4",True)):
        oracle=RecoveryOracle(cells,catalog)
        result=solve_master(catalog,oracle,with_cells=True,move_budget=64,seconds=75.,require_successor=active)
        plan,load,seats,debt=catalog.decode(result.selected)
        vals=physical_replay(result,ref,cells)
        failed=set(result.health.violated)
        for t in range(len(load)):
            for p in range(3):
                checks.append((method,t,p+1,(t,p) in failed))
        rows.append(dict(method=method,reverse_successor=active,jobs=len(plan),switched_jobs=int(np.any(plan!=original,axis=1).sum()),
            uncovered_port_slots=len(failed),minimum_backward_slack=result.health.worst_service,
            violated_electric_boxes=result.health.outside_cells,master_cost=result.cost,dual_bound=result.lower_bound,
            mip_gap=result.gap,seconds=result.elapsed_s,separation_rounds=result.iterations,added_rows=result.cut_count,**vals))
        np.savez_compressed(OUT/f"strict_predecessor_{method}.npz",plan=plan,load=load,seats=seats,pending=debt,
                           battery=ref["battery"],q_kvar=cells.q_kvar.to_numpy())
        print(rows[-1],flush=True)
    if rows[-1]["uncovered_port_slots"] or any(r["violated_electric_boxes"] for r in rows):
        raise ArithmeticError("Uncertified operating point")
    pd.DataFrame(rows).to_csv(OUT/"strict_predecessor_ablation.csv",index=False)
    pd.DataFrame(checks,columns="method slot failed_port outside_predecessor".split()).to_csv(OUT/"strict_predecessor_checks.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(1):run()
