"""Hold all 54 paired contingencies fixed and vary the number of armed transfer paths."""
import numpy as np
import pandas as pd
from case_partition_trials import FiniteRackSeparation
from inputs import OUT

def run(tag="M4",prefix="",event_start=False):
    solver=FiniteRackSeparation(arm_budget=12,tag=tag,event_start=event_start)
    table=[]
    for budget in (2,4,6,8,10,12):
        ps=np.flatnonzero(solver.count<=budget)
        rows=solver.solve(policy_ids=ps)
        exact=np.min(solver.base[ps]+solver.loss[ps].max(axis=1))
        if abs(rows[-1][3]-exact)>1.e-9 or abs(rows[-1][2]-exact)>1.e-9:
            raise ArithmeticError("Scenario separation failed the enumerated minimax value")
        for row in rows:table.append((budget,exact,*row))
    pd.DataFrame(table,columns=["arms","explicit_optimum","iteration","active","lower_USD","upper_USD","violation_USD","gap","worst_scenario","policies","scenarios","master_ms"]).to_csv(OUT/(prefix+"rack_policy_budget_bounds.csv"),index=False)
if __name__=="__main__":run()
