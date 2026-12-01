"""Names of the formal method implementations and their immutable comparator actions."""
from study_paths import CONFIG
import json
from hashlib import sha256
import numpy as np
from inputs import OUT

METHODS = ("M1","M2","M3","M4ramp14")

def fast_result(method):
    if method not in METHODS:
        raise ValueError("Unknown policy: " + method)
    if method=="M1":return "held_fast_M1"
    return ("internal_fast_" if method in ("M3","M4ramp14") else "frozen_fast_") + method

def validate_frozen_inputs():
    recorded = json.loads((CONFIG / "published_baseline_actions.json").read_text("utf8"))
    if set(recorded)!=set(METHODS[:3]):
        raise ValueError("Missing published comparator")
    with np.load(OUT/"method_fast_window.npz") as original:
        for method in METHODS[:3]:
            with np.load(OUT/("frozen_fast_"+method+".npz")) as replay, np.load(OUT/f"day_{method}.npz") as day, np.load(OUT/f"assign_{method}.npz") as plan:
                arrays = {"jobs":plan["plan"],"storage_five_min":day["battery"],"seats":day["seats"]}
                for fraction in (25,50,100):
                    for signal in ("load","battery"):
                        key = f"{fraction}_{method}_{signal}"
                        if not np.array_equal(original[key],replay[key]):
                            raise ArithmeticError("Physical replay altered the baseline control " + key)
                        arrays[key] = replay[key]
                for label,x in arrays.items():
                    if sha256(np.ascontiguousarray(x).tobytes()).hexdigest()!=recorded[method][label]:
                        raise ArithmeticError(f"Published baseline changed: {method} {label}")
    import pandas as pd
    journal=pd.read_csv(OUT/"reference_M1_memory_commands.csv")
    reserve=float(pd.read_csv(OUT/"reference_M1_reserve_mpc.csv").iloc[56].reserve_kW)
    with np.load(OUT/"reference_M1_meter_memory.npz") as source,np.load(OUT/"held_fast_M1.npz") as formal:
        for slew,group in journal.groupby("slew_kW_s"):
            group=group.sort_values("second");prefix=f"{int(slew/4)}_M1_"
            measured=group.previous_meter_kW.to_numpy()
            if len(group)!=300 or not np.allclose(np.r_[0.,group.endpoint_meter_kW.to_numpy()[:-1]],measured):
                raise ArithmeticError("Unpaired M1 metering clock")
            previous_bank=np.r_[0.,group[["bank_A_kW","bank_B_kW","bank_C_kW"]].sum(axis=1).to_numpy()[:-1]]
            expected=np.clip(previous_bank+np.diff(np.r_[0.,measured]),-reserve,reserve)
            if not np.allclose(expected,group.requested_kW,atol=1e-8):
                raise ArithmeticError("M1 setpoint is inconsistent with the source meter and reserve")
            for signal in ("load","battery"):
                if not np.array_equal(source[prefix+signal],formal[prefix+signal]):
                    raise ArithmeticError("Formal replay changed the M1 issued signal")
