"""Re-evaluate theorem inequalities, local certificates and dated settlement from the issued dispatch."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import pandas as pd
from threadpoolctl import threadpool_limits
from planned_metric_trials import spectrum_rows
from planned_table_trials import historical_solve,section
from requalified_normal import CASES
from inputs import OUT

def run():
    tag=CASES["M4"]
    spectrum_rows(tag,"issued_")
    samples=[("small",168)]+[("full",slot) for slot in range(0,288,6)]
    with ProcessPoolExecutor(4) as pool:
        daily=pool.submit(historical_solve,True)
        rows=list(pool.map(partial(section,tag=tag),samples,chunksize=2))
        daily.result()
    pd.DataFrame(rows,columns="scope slot cells accepted reference false_positive direction_error_kW offline_s online_us".split()).to_csv(OUT/"issued_planned_partition_scales.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
