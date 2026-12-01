"""Controlled workload-size scan at a common mixed-integer time and gap budget."""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from inputs import OUT
from dispatch import assignment


def run_one(config):
    method,n=config
    saved=OUT/f"scale_{method}_{n}.npz"
    with threadpool_limits(1):
        assignment(method,n,saved,24.)
    d=np.load(saved)
    return dict(method=method,cohorts=n,seconds=float(d["seconds"]),nvar=int(d["nvar"]),
                rows=int(d["nrow"]),nonzero=int(d["nnz"]),gap=float(d["solver_gap"]),
                primal=float(d["objective"]),dual=float(d["solver_bound"]))


def study():
    counts=(39,78,117,156,195,234,273,312,351,390)
    jobs=[(m,n) for n in counts for m in ("M3","M4")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(run_one,jobs))
    df=pd.DataFrame(records)
    df.to_csv(OUT/"cohort_scalability.csv",index=False)


if __name__=="__main__":
    study()
