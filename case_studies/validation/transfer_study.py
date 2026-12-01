"""Independent circuit and task replay of common preventive switch states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from checkpoints import normal
from rack_transfer import decide_fault, rack_loads, TransferEquipment
from task_recovery import PortRecovery
from inputs import OUT


STUDY_SLOTS = (48, 96, 144, 168, 216, 252)
METHODS = ("M1", "M2", "M3", "M4")


def run_method(method, slots=STUDY_SLOTS):
    from threadpoolctl import threadpool_limits
    tables = []
    local = []
    traces = {}
    prices = np.load(OUT / "day_input.npz")["price"]
    equip = TransferEquipment()
    with threadpool_limits(1):
        cohort = normal(method)
        foundation = rack_loads(method)
        for slot in slots:
            common = None
            for port in range(3):
                arm, route, retained, worst, battery = decide_fault(method, slot, port, foundation)
                if common is not None and arm != common:
                    raise ArithmeticError("A pre-fault switch state depends on the future fault.")
                common = arm
                stage = PortRecovery(method, port, slot, 6, cohort,
                                     wiring=(route, retained, foundation[0]))
                row, trace = stage.run()
                warm = sum(bin(x).count("1") for x in arm)
                add_kwh = warm * equip.armed_standby_w / 1000 * (5 / 60)
                row.update(armed_racks=warm, prearmed_masks="-".join(map(str, arm)),
                           prearm_window_kWh=add_kwh,
                           prearm_window_USD=add_kwh * prices[slot] / 1000,
                           local_racks_retained=sum(x is not None and x.retained for x in retained),
                           minmax_model_penalty=worst, battery_admission_kW=battery.sum())
                tables.append(row)
                traces[f"s{slot}_p{port + 1}"] = trace
                for r, item in enumerate(retained):
                    if item is None:
                        record = dict(eligible=False, retained=False, minimum_v=None, peak_i=None,
                                      connect_s=None, restart_s=None, capacitance=None)
                    else:
                        record = item.__dict__.copy()
                    local.append(dict(method=method, slot=slot, failed_port=port + 1, rack=r + 1,
                                      alternate_port=route[r] + 1, armed=(arm[port] >> r) & 1,
                                      nominal_rack_kW=foundation[0][slot, port, r], **record))
    frame = pd.DataFrame(tables)
    n = len(slots)
    frame.to_csv(OUT / f"dual_feed_{method}_{n}.csv", index=False)
    pd.DataFrame(local).to_csv(OUT / f"rack_circuits_{method}_{n}.csv", index=False)
    np.savez_compressed(OUT / f"dual_feed_paths_{method}_{n}.npz", **traces)
    return method, int(frame.all_restored.sum()), len(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--slots", nargs="+", type=int)
    args = parser.parse_args()
    slots = list(STUDY_SLOTS) if args.slots is None else args.slots
    if args.method:
        print(run_method(args.method, slots), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=4) as executor:
            out = list(executor.map(run_method, METHODS, [slots] * 4))
        dfs = [pd.read_csv(OUT / f"dual_feed_{method}_{len(slots)}.csv") for method in METHODS]
        pd.concat(dfs, ignore_index=True).to_csv(OUT / "dual_feed_cases.csv", index=False)
        print(out, flush=True)


if __name__ == "__main__":
    main()
