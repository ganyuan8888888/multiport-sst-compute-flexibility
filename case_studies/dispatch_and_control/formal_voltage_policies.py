"""Replay the four published decisions under an identical, unanticipated feeder voltage change.

The 24 h commitments come from the four actual schedules. A drop at the source
activates the common grid-code voltage regulator and current limiter only.
The regulator sees PCC active power, reactive reference and network voltages.
It cannot inspect jobs, SOC, thermal states or the recovery kernel. The separate
duration-optimal search is an engineering benchmark and never supplies a command.
"""
import hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT, NT
from network import background, sweep
from electrical import electrical_input, CELLS, R_WIND, BusModel
from thermal import mission
from recovery import snapshot, kernel
from certified_operating_query import AdmittedCommand
from feeder_voltage_experiment import voltage_feedback, saturation

POLICIES = (
    ("M1", "M1", "Risk-aware aggregate scheduling"),
    ("M2", "M2", "Post-fault reactive restoration"),
    ("M3", "M3", "Dynamic and electrothermal scheduling"),
    ("M4", "M4ramp14", "Preventive recovery and certified scheduling"),
)

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()

def normal_feeder_request(d, background_pu, weight):
    p, node = d["pg"], int(d["node"])
    q = np.zeros_like(p)
    for _ in range(10):
        v = sweep(background_pu, p, q, node)[0]
        dv = sweep(background_pu, p, q + 1., node)[0] - v
        dq = -np.sum((v - 1.) * dv, axis=1) / (np.sum(dv * dv,axis=1) + 1.2e-9 / weight)
        cap = np.sqrt(np.maximum(0., (1250. * v[:,node-1])**2 - p*p))
        update = np.clip(q + dq, -cap, cap)
        if np.max(abs(update-q)) < .005:
            break
        q = update
    return q

def internal_guard(d):
    # This is a gate on an already selected macro command. It feeds no
    # operating information into either external/aggregate baseline method.
    if (np.any(abs(d["phase"]) > .85) or np.any(d["rms"] > [38.,28.,28.,28.])
            or np.max(d["Tj"]) > 88. or np.min(d["alpha"]) < 6.):
        raise ArithmeticError("Dynamic or electrothermal schedule rejected")

def issue_schedule(method, d, bg, inference):
    counts = dict(dynamic_state_checks=0, inverse_port_calls=0, certified_queries=0)
    if method in ("M3", "M4"):
        internal_guard(d)
        counts["dynamic_state_checks"] = len(d["pg"])
    if method != "M4":
        return normal_feeder_request(d, bg, 1. if method=="M3" else .85), counts
    adapter = AdmittedCommand()
    q = np.empty(NT)
    for slot in range(NT):
        energy0 = d["energy"][slot-1] if slot else np.full(3,100.)
        temp0 = d["Tj"][slot-1] if slot else np.full(4,38.)
        cmd = adapter.query(slot, d["load"][slot], d["seats"][slot],
                            d["pending"][slot], energy0, temp0)
        counts["certified_queries"] += 1
        if cmd is None:
            raise ArithmeticError(f"Uncertified scheduled command at {slot}")
        for port in range(3):
            cap, e, h, debt = snapshot(port,d["seats"][slot],d["energy"][slot],
                    d["Tj"][slot,1:],d["pending"][slot,port],inference[slot])
            slack = kernel(cap)[0,e,h,0] - debt
            counts["inverse_port_calls"] += 1
            if slack < 0:
                raise ArithmeticError(f"Normal recovery gate rejected {slot}, port {port}")
        q[slot] = cmd
    return q, counts

def run():
    bg = background()
    inference = np.load(OUT/"day_input.npz")["inference"]
    rows, checks = [], []
    for method, stem, label in POLICIES:
        with np.load(OUT/f"day_{stem}.npz") as z:
            d = dict(z)
        plan = np.load(OUT/f"assign_{stem}.npz")["plan"]
        q, calls = issue_schedule(method,d,bg,inference)
        node = int(d["node"])
        if np.max(abs(q-d["q"])) > .012 or len(plan)!=390:
            raise ArithmeticError("Issued command differs from original schedule " + method)
        # This measurement is downstream of every policy. No acceptance,
        # command substitution or candidate ranking occurs in this replay.
        rms = np.array([electrical_input(kw*1000.)[1] for kw in d["load"]-d["battery"]])
        temp, diss, _, _, _ = mission(rms)
        p = (d["load"]-d["battery"]).sum(1) + CELLS*(4*diss+R_WIND*rms**2).sum(1)/1000.
        if np.max(abs(p-d["pg"])) > 2e-6 or np.max(abs(temp-d["Tj"])) > 1e-6:
            raise ArithmeticError("Measurement replay differs from physical schedule")
        for source in (1.04,1.02):
            # On the recorded day the common protection only saturates.
            # An unannounced source step activates the same Volt/var backup on all four.
            reactive = (saturation(p,q,bg,node,source) if source==1.04 else
                        voltage_feedback(p,q,bg,node,source))
            v, amps, _ = sweep(bg,p,reactive,node,vsub=source)
            if np.max(np.hypot(p,reactive)-1250*v[:,node-1]) > .002 or amps.max()>300.:
                raise ArithmeticError("Infeasible hardware action")
            load_bus = v[:,1:]
            short = np.maximum(0.,.95-load_bus.min(1)) + np.maximum(0.,load_bus.max(1)-1.05)
            rows.append(pd.DataFrame(dict(method=method,source_pu=source,slot=np.arange(NT),
                node=node,P_kW=p,Q_native_kvar=q,Q_delivered_kvar=reactive,minimum_pu=load_bus.min(1),
                maximum_pu=load_bus.max(1),maximum_abs_dev_pu=abs(load_bus-1.).max(1),
                voltage_violation=(short>1e-7).astype(int),shortfall_pu=short,peak_line_A=amps.max(1),
                limiting_bus=load_bus.argmin(1)+2)))
        checks.append(dict(method=method,design=label,jobs=len(plan),slots=NT,job_file=f"assign_{stem}.npz",
               day_file=f"day_{stem}.npz",jobs_sha256=digest(plan),battery_sha256=digest(d["battery"]),
               issued_Q_sha256=digest(q),**calls))
    log = pd.concat(rows,ignore_index=True)
    trace = pd.DataFrame(checks)
    if list(trace.inverse_port_calls)!=[0,0,0,3*NT] or list(trace.certified_queries)!=[0,0,0,NT]:
        raise ArithmeticError("Exclusive mechanism was invoked by another policy")
    if list(trace.dynamic_state_checks)!=[0,0,NT,NT] or len(log)!=8*NT:
        raise ArithmeticError("Method matrix or time horizon differs from the plan")
    log.to_csv(OUT/"formal_policy_feeder.csv",index=False)
    trace.to_csv(OUT/"formal_voltage_decision_trace.csv",index=False)
    print("Formal weak-source durations (min)",(5*log[log.source_pu==1.02].groupby("method").voltage_violation.sum()).to_dict())

if __name__=="__main__":
    with threadpool_limits(1):
        run()
