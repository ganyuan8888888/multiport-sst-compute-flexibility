"""Bind a conditional P–Q experiment to its actual schedule, forecast and results."""
import os
import numpy as np
import pandas as pd
from inputs import OUT

TABLE_RUN=os.environ.get("SST_TABLE_PANEL_PQ")=="1"
ISSUED=TABLE_RUN or os.environ.get("SST_ISSUED_PQ")=="1"
if TABLE_RUN:
    from table_panel_data import schedule, normal_slots
    POLICY=schedule("R5","M4")
else:
    POLICY="M4thermalAllocation" if ISSUED else "M4"

def result(name):
    return OUT/(("r5_panel_" if TABLE_RUN else "issued_" if ISSUED else "")+name)

def scheduled_day():
    day = dict(np.load(OUT / f"day_{POLICY}.npz"))
    if TABLE_RUN:
        from network import sweep, background
        ledger = normal_slots().query("method=='M4'").sort_values("slot")
        day["pg"] = ledger.grid_kW.to_numpy()
        day["q"] = ledger.reactive_kvar.to_numpy()
        volts, current, _ = sweep(background(), day["pg"], day["q"], int(day["node"]))
        np.testing.assert_allclose(volts[:,1:].min(1), ledger.min_pu, rtol=0, atol=1e-8)
        np.testing.assert_allclose(volts[:,1:].max(1), ledger.max_pu, rtol=0, atol=1e-8)
        day["v"], day["iline"] = volts, current
    return day


def reactive_commands():
    if TABLE_RUN:
        return normal_slots().query("method=='M4'").set_index("slot").sort_index().reactive_kvar
    if ISSUED:
        values=pd.read_csv(OUT/"requalified_normal_slots.csv").query("method=='M4'").set_index("slot").reactive_kvar
    else:
        values=pd.read_csv(OUT/"robust_admission_cells.csv").set_index("slot").q_kvar
    return values.sort_index()
