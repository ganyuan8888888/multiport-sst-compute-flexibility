"""Daily metered costs at a common number of timely restorations and common AC limits."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from feeder_voltage_experiment import saturation
from inputs import OUT, DT
from network import background, sweep
from rack_transfer import TransferEquipment
from requalified_normal import CASES


def run():
    cases = pd.read_csv(OUT / "issued_budget_cases.csv")
    nominal = pd.read_csv(OUT / "requalified_normal_metrics.csv").set_index("method")
    slots = pd.read_csv(OUT / "requalified_normal_slots.csv")
    price = np.load(OUT / "day_input.npz")["price"]
    bg = background()
    standby_kW = TransferEquipment().armed_standby_w / 1000.
    rows = []
    for method, tag in CASES.items():
        day = np.load(OUT / f"day_{tag}.npz")
        native = slots[slots.method == method].set_index("slot").reindex(np.arange(len(price)))
        policy = nominal.loc[method]
        base = native.grid_kW.to_numpy() - policy.armed_racks * standby_kW
        node = int(day["node"])
        fees = policy.delay_USD + policy.migration_USD + policy.throughput_USD
        for budget, events in cases[cases.method == method].groupby("budget"):
            if len(events) != 18 or events.duplicated(["fault_slot", "failed_port"]).any():
                raise ValueError("Incomplete matched recovery experiments")
            power = base + budget * standby_kW
            reactive = saturation(power, day["q"].copy(), bg, node, 1.04)
            voltage, amps, _ = sweep(bg, power, reactive, node)
            afe_ratio = np.hypot(power, reactive) / (1250. * voltage[:, node-1])
            normal_ok = voltage.min() >= .95 and voltage.max() <= 1.05 and amps.max() <= 300. and afe_ratio.max() <= 1. + 1.e-8
            daily = np.dot(power, price) * DT / 1000. + fees
            if budget == policy.armed_racks and not np.isclose(daily, policy.metric_1, rtol=0., atol=1.e-8):
                raise ArithmeticError("Daily charges disagree with the nominal common-resource table")
            recovery = events.recovery_electricity_USD.mean()
            rows.append(dict(method=method, racks=budget, timely_events=int(events.all_restored.sum()),
                total_events=len(events), normal_AC_ok=normal_ok, service_completed_percent=policy.metric_3,
                min_V_pu=voltage[:, 1:].min(), max_V_pu=voltage[:, 1:].max(), max_line_A=amps.max(),
                max_AFE_fraction=afe_ratio.max(), normal_day_USD=daily, mean_event_extra_USD=recovery,
                day_plus_one_test_event_USD=daily+recovery))
    levels = pd.DataFrame(rows)
    levels.to_csv(OUT / "matched_recovery_daily_costs.csv", index=False)
    frontier = []
    for target in range(1, 19):
        for method in CASES:
            eligible = levels[(levels.method == method) & levels.normal_AC_ok &
                (levels.timely_events >= target) & (levels.service_completed_percent >= 100.-1.e-8)]
            if eligible.empty:
                frontier.append(dict(target_successes=target, method=method, feasible=False))
                continue
            cheapest = eligible.sort_values(["day_plus_one_test_event_USD","racks"]).iloc[0]
            frontier.append(dict(target_successes=target, method=method, feasible=True,
                minimum_racks=int(eligible.racks.min()), cost_minimizing_racks=int(cheapest.racks),
                timely_events=int(cheapest.timely_events), normal_day_USD=cheapest.normal_day_USD,
                mean_event_extra_USD=cheapest.mean_event_extra_USD,
                day_plus_one_test_event_USD=cheapest.day_plus_one_test_event_USD))
    pd.DataFrame(frontier).to_csv(OUT / "matched_recovery_cost_frontier.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
