"""Matched standby controls and budget sensitivity at fixed hardware and job cohorts."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checkpoints import normal
from inputs import OUT
from rack_transfer import decide_fault, rack_loads
from task_recovery import PortRecovery
from transfer_study import STUDY_SLOTS, METHODS


def controls(method):
    results = []
    with threadpool_limits(1):
        base = normal(method, save=False)
        plant = rack_loads(method)
        # Both controls are deliberately available to every normal assignment, including baselines.
        policies = [("all warm", (15, 15, 15), 12), ("all cold", (0, 0, 0), 0)]
        if method == "M4":
            policies.extend([("optimized budget 4", None, 4), ("optimized budget 8", None, 8)])
        for name, fixed, budget in policies:
            for slot in STUDY_SLOTS:
                for port in range(3):
                    mask, route, circuit, worst, batt = decide_fault(method, slot, port, plant,
                                                                       override=fixed, arm_limit=budget)
                    policy = PortRecovery(method, port, slot, 6, base, wiring=(route, circuit, plant[0]))
                    row, _ = policy.run()
                    row.update(control=name, warm_count=sum(bin(k).count("1") for k in mask),
                               rack_retained=sum(x is not None and x.retained for x in circuit))
                    results.append(row)
    table = pd.DataFrame(results)
    table.to_csv(OUT / f"standby_controls_{method}.csv", index=False)
    return method, len(results)


def run():
    with ProcessPoolExecutor(max_workers=4) as executor:
        print(list(executor.map(controls, METHODS)), flush=True)
    tables = [pd.read_csv(OUT / f"standby_controls_{m}.csv") for m in METHODS]
    pd.concat(tables, ignore_index=True).to_csv(OUT / "standby_controls.csv", index=False)


if __name__ == "__main__":
    run()
