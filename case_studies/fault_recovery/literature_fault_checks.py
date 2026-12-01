"""Run the two external-information policies after isolation and meter the issued actions."""
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inputs import OUT
from mission_domain_trials import fault_missions
from rack_transfer import rack_loads, decide_fault
from transfer_study import STUDY_SLOTS


def run():
    import rack_transfer
    for method in ("M1", "M2"):
        foundation = rack_loads(method)
        observed = []
        clean_day = {k:v for k,v in foundation[-1].items() if k not in {"Tj","alpha","rms","phase","mu","damage","sink"}}
        public_inputs = (*foundation[:-1], clean_day)
        with patch.object(rack_transfer, "policy_set", side_effect=AssertionError("Internal SST route scoring leaked")), \
             patch.object(rack_transfer, "preventive", side_effect=AssertionError("Inverse recovery leaked")):
            for slot in STUDY_SLOTS:
                for port in range(3):
                    arm, route, _, _, batt = decide_fault(method,slot,port,public_inputs)
                    observed.append((method,slot,port+1,*route,arm[port],sum(batt)))
        pd.DataFrame(observed,columns="method slot port rack0 rack1 rack2 rack3 mask storage_kW".split()).to_csv(
            OUT/("external_fault_commands_"+method+".csv"),index=False)
    terminal = fault_missions(("M1","M2"),"external_fault_missions.csv")
    if len(terminal)!=36 or terminal.duplicated(["method","fault_slot","failed_port"]).any():
        raise ArithmeticError("Incomplete paired external restoration cases")
    terminal.to_csv(OUT/"external_fault_cases.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        run()
