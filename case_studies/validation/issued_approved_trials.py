"""Repeat the approved physical experiments on the issued schedules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from requalified_normal import CASES


def run(mode):
    with threadpool_limits(1):
        if mode == "bands":
            from matched_band_mission import resolved_assignment_mission
            resolved_assignment_mission(CASES["M4"], "issued_")
        elif mode == "tree":
            from partition_benchmark import stress
            stress(CASES["M4"], "issued_box_")
        else:
            from paired_parameter_trials import method_trials
            base = pd.read_csv(OUT / "paired_device_fabric_trials.csv", nrows=0).columns.to_list()
            cols = base + ["mask_A", "mask_B", "mask_C", "armed_racks", "standby_USD"]
            batches=[]
            for m, tag in CASES.items():
                rows=method_trials(tag,policy=m,record_arming=True)
                frame=pd.DataFrame(rows,columns=cols).assign(method=m)
                frame["normal_slot_USD"]+=frame.standby_USD
                frame["slot_plus_recovery_USD"]+=frame.standby_USD
                batches.append(frame)
            data=pd.concat(batches,ignore_index=True)
            equal=pd.read_csv(OUT / "requalified_fault_device_fabric.csv")
            keys=["method","sample"]
            inputs=["slot","failed_port","leak_P","leak_A","leak_B","leak_C","thermal_factor","bandwidth_factor"]
            if len(data)!=128 or data.duplicated(keys).any() or not np.allclose(
                    data.set_index(keys).sort_index()[inputs], equal.set_index(keys).sort_index()[inputs]):
                raise ValueError("Native pre-arming and equal powered reserve must replay the same physical draws")
            if not np.allclose(data.slot_plus_recovery_USD,data.normal_slot_USD+data.recovery_USD):
                raise ArithmeticError("Standby and recovery charges do not close")
            data.to_csv(OUT/"issued_native_device_fabric.csv",index=False)
        print(mode, "complete", flush=True)


if __name__ == "__main__":
    modes=("bands","tree","faults")
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=(*modes,"all"),nargs="?",default="all")
    mode=parser.parse_args().mode
    if mode=="all":
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run,modes))
    else:
        run(mode)
