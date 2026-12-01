"""Regenerate theorem-bound and recovery-time evidence from the study inputs."""
from threadpoolctl import threadpool_limits
from planned_metric_trials import spectrum_rows,witnesses
from case_recovery_sections import witness_table
from r3_recovery_validation import CASES,verify_frontiers,path_trials,event_trials,resource_trials,witness_coverage
from r3_deadline_dispatch import test_deadlines
from r3_event_deadline import run as event_deadlines
from r3_prefault_timing import run as prefault_timing
from r3_joint_headroom import run as headroom
from r3_twenty_minutes import run as twenty_minutes
from r3_retained_seats import run as retained_seats


def run():
    with threadpool_limits(1):
        spectrum_rows(CASES["M4"],"issued_")
        witness_table()
        witnesses()
        for trial in (verify_frontiers,path_trials,event_trials,resource_trials,witness_coverage,
                      test_deadlines,event_deadlines,prefault_timing,headroom,twenty_minutes,retained_seats):
            print(f"{trial.__module__}.{trial.__name__}",flush=True)
            trial()


if __name__=="__main__":
    run()
