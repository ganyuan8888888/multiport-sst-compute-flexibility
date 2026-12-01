"""Run the shared normal-operation router on M3's reconstructed reservations."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from checkpoints import read_plan
from inference_service import simulate_day
from inputs import OUT
from r5_service_evidence import selector


def run():
    tag='M3NativeRequest'
    with np.load(OUT/f'day_{tag}.npz') as day:
        capacity=day['seats'].copy()
    for job in read_plan(tag):
        capacity[job.start_slot:job.start_slot+job.duration,job.port]-=job.servers
    expected=pd.read_parquet(OUT/'r5_causal_inference_requests.parquet').sort_values('request').reset_index(drop=True)
    with TemporaryDirectory(dir=OUT) as scratch:
        prefix=(Path(scratch).relative_to(OUT)/'matched_m3').as_posix()
        trial=simulate_day(capacity,selector,output_prefix=prefix).sort_values('request').reset_index(drop=True)
        pd.testing.assert_frame_equal(trial,expected,check_exact=True)
    evidence=pd.DataFrame([dict(method='M3',schedule=tag,router='same normal router as M4',
        requests=len(trial),request_and_service_rows_identical=True,P99_s=trial.latency_s.quantile(.99),
        served_port_digest=sha256(trial.port.to_numpy(dtype='<i8').tobytes()).hexdigest())])
    evidence.to_csv(OUT/'r5_shared_router_check.csv',index=False)
    print(evidence.to_string(index=False),flush=True)


if __name__=='__main__':
    run()
