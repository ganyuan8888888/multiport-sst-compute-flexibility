"""Repeat operating-point-dependent validation experiments on the issued M4 schedule.

The reference for the certified-set algorithm stays fixed so a changed physical
domain cannot be mistaken for an improvement of the approximation.
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
from threadpoolctl import threadpool_limits
from requalified_normal import CASES

PREFIX="issued_"

def compute(group):
    tag=CASES["M4"]
    with threadpool_limits(1):
        if group=="operating":
            from case_operating_trials import workpoint_sweep,switch_transient,matched_task_replay
            for study in (workpoint_sweep,switch_transient,matched_task_replay):study(tag,PREFIX)
        elif group=="frequency":
            from multisine_identification import study
            from spectral_diagnostics import transfer_landscape
            study(tag,PREFIX);transfer_landscape(tag,PREFIX)
        elif group=="storage":
            from case_storage_envelope import sweep
            sweep(tag,PREFIX)
        elif group=="ablation":
            from broadband_task_control import analyze
            from sampled_reserve_replay import run
            analyze(tag,PREFIX);run(tag,PREFIX)
        elif group=="master":
            from case_partition_trials import remainder_trial,separation_study
            from directional_certification_trials import phases,separation
            from rack_policy_budgets import run
            remainder_trial(tag,PREFIX);phases(tag,PREFIX)
            separation_study(tag,PREFIX,True);run(tag,PREFIX,True);separation(tag,PREFIX,True)
        elif group=="rays":
            from support_certification import directional_study
            directional_study(prisms=True,prefix=PREFIX)
        print(group,"complete",flush=True)

if __name__=="__main__":
    groups=("frequency","ablation","operating","master","storage","rays")
    ap=argparse.ArgumentParser();ap.add_argument("group",nargs="?",choices=("all",*groups),default="all")
    target=ap.parse_args().group
    if target=="all":
        with ProcessPoolExecutor(4) as pool:list(pool.map(compute,groups))
    else:compute(target)
