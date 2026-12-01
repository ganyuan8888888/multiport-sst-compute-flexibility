"""Try a native simplex basis between adjacent bank subproblems of the issued R5 schedule."""
import argparse
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from commutation_losses import Curves
from dispatch import base
from inputs import OUT
from r5_active_pool_trials import sized_case
from r5_causal_bank_control import placement,solve,UPDATE
from r5_request_feedback import startup_meter


class BankSimplex:
    def __init__(self,engine):
        self.engine=engine
        self.bases={}
        self.stages=[]

    def __call__(self,c,A,lb,ub,lo,hi):
        start=perf_counter()
        highspy=self.engine
        lp=highspy.HighsLp()
        lp.num_col_,lp.num_row_=A.shape[1],A.shape[0]
        lp.col_cost_,lp.col_lower_,lp.col_upper_=c,lo,hi
        lp.row_lower_,lp.row_upper_=lb,ub
        lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_=A.indptr
        lp.a_matrix_.index_=A.indices
        lp.a_matrix_.value_=A.data
        solver=highspy.Highs()
        for key,value in (("output_flag",False),("threads",1),("solver","simplex")):
            solver.setOptionValue(key,value)
        solver.passModel(lp)
        signature=(A.shape,A.indptr.tobytes(),A.indices.tobytes())
        reused=signature in self.bases and solver.setBasis(self.bases[signature])==highspy.HighsStatus.kOk
        solver.run()
        status=solver.getModelStatus()
        ok=status==highspy.HighsModelStatus.kOptimal
        x=np.array(solver.getSolution().col_value) if ok else None
        if ok:
            activity=A@x
            if (np.any(activity>ub+1e-6) or np.any(activity<lb-1e-6) or
                    np.any(x<lo-1e-6) or np.any(x>hi+1e-6)):
                raise ArithmeticError("Simplex basis returned a physically infeasible bank dispatch")
            self.bases[signature]=solver.getBasis()
        self.stages.append(dict(stage=len(self.stages)+1,reused_basis=reused,status=str(status),
            objective=float(c@x) if ok else np.nan,iterations=solver.getInfo().simplex_iteration_count,
            elapsed_s=perf_counter()-start))
        return SimpleNamespace(success=ok,x=x,message=str(status))


def run(solver_path=None):
    if solver_path is not None:
        sys.path.insert(0,str(solver_path.resolve()))
    if sys.platform=="win32" and sys.version_info[:2]==(3,9) and version("highspy")=="1.14.0":
        raise RuntimeError("The installed 1.14.0 binary failed to load on this host. "
                           "Run python -m pip install --no-deps --target <folder> highspy==1.8.1 "
                           "and pass --solver-path <folder> for this optional timing trial.")
    import highspy
    inputs=base();curves=Curves()
    duty,latency,part=sized_case("one_active")
    meter=startup_meter(UPDATE)
    with TemporaryDirectory(dir=OUT) as temp:
        plan,state,delta,_=placement(inputs,temp,True,True)
    from r5_routed_dispatch import issue,settle,common_standing
    rows=[]
    for tag,solver in (("M4VoltageExchange",None),("M4BasisVoltageExchange",BankSimplex(highspy))):
        start=perf_counter()
        result,reason=solve(inputs,plan,state,delta,"exchange_floor",duty[:UPDATE].copy(),
                            curves,meter,participation=part,continuous_solver=solver)
        elapsed=perf_counter()-start
        if result is None:raise ArithmeticError(reason)
        bank,soc=result[:2]
        if solver is None:
            reference=bank
        else:
            pd.DataFrame(solver.stages).to_csv(OUT/"r5_bank_basis_stages.csv",index=False)
            issue("M4",tag,plan,(bank,soc),duty,np.zeros(288),delta,"sized",adjust_q=True,fast_voltage=True)
        row,_=settle("M4",tag,common_standing(),latency)
        row.update(bank_elapsed_s=elapsed,max_difference_from_issue_kW=abs(reference-bank).max())
        rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"r5_bank_basis_trial.csv",index=False)
    print(frame[["schedule","bank_elapsed_s","metric_1","metric_2","metric_5","metric_13","metric_14",
                 "max_difference_from_issue_kW"]].to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-path",type=Path)
    run(parser.parse_args().solver_path)
