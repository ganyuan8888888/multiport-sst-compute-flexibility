"""Held-out manufacturer duty curves and independent durable-byte event accounting."""
from collections import defaultdict
import fitz
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from device_characterization import frame, read_curve
from inputs import DATA, OUT


def thermal():
    with np.load(OUT / "device_curves.npz") as source:
        resistance, tau = source["foster_K_W"], source["foster_s"]
    with fitz.open(DATA / "wolfspeed.pdf") as pdf:
        page = pdf[5].get_drawings()
    axes = frame(page, 9, 1e-6, 10., 1e-3, 1., True, True)
    times = np.geomspace(1.05e-6, 9.9, 121)
    rows = []
    for idx, duty in enumerate((.5, .3, .1, .05, .02, .01), 10):
        x, y = read_curve(page[idx], axes)
        independent = np.interp(np.log(times), np.log(x), y)
        # Peak temperature at the end of a periodic rectangular pulse of unit power.
        predicted = ((-np.expm1(-times[:,None]/tau))/(-np.expm1(-times[:,None]/(tau*duty)))) @ resistance
        for width, actual, model in zip(times, independent, predicted):
            rows.append((duty, width, actual, model, model-actual))
    out = pd.DataFrame(rows, columns="duty pulse_width_s datasheet_K_per_W model_K_per_W residual_K_per_W".split())
    if not np.all(np.isfinite(out)) or len(out) != 726:
        raise ArithmeticError("Incomplete thermal impedance curves")
    out.to_csv(OUT / "r20c_thermal_duty_holdout.csv", index=False)


def durable_evidence(sim):
    """Read completed byte transfers and calculate each task's first durable completion."""
    from fabric import FlowState
    jobs = []
    storage = sim.traffic
    writes = defaultdict(list)
    for seq, tag in storage.owner.items():
        writes[tag].append(sim.fabric.flows[seq])
    events = defaultdict(list)
    for tag, shards in writes.items():
        if tag[0] not in sim.tasks or not all(f.state==FlowState.COMPLETE for f in shards):
            continue
        events[tag[0]].append((max(f.end for f in shards),storage.writes[tag].work))
    migrated = defaultdict(list)
    for f in sim.fabric.flows.values():
        if f.kind == "save":
            migrated[f.owner,round(f.start,8)].append(f)
    for stamp, jid, kind, claimed in sim.events:
        if kind != "save":
            continue
        shards = migrated[jid,round(stamp,8)]
        if shards and all(f.state==FlowState.COMPLETE for f in shards):
            events[jid].append((max(f.end for f in shards),claimed))
    last, debt = sim.start, 0.
    for jid, task in sim.tasks.items():
        saved = task.initial_saved
        first = sim.start if saved>=task.target-1.e-6 else np.nan
        for stamp, value in sorted(events[jid]):
            if stamp<sim.start-1e-8 or stamp>sim.end+1e-8:
                continue
            saved = max(saved,min(value,task.target))
            if np.isnan(first) and saved>=task.target-1.e-6:
                first=stamp
        if np.isfinite(first):
            last=max(last,first)
        debt+=max(0.,task.target-saved)
        jobs.append((jid,task.target,task.initial_saved,saved,first-sim.start))
    return jobs, len(events), debt, last-sim.start


def service(method="M4ramp14",prefix="",budget=None,evidence_stem="r20d"):
    from rack_transfer import rack_loads, decide_fault
    from checkpoints import normal
    from task_recovery import PortRecovery
    base = rack_loads(method)
    hist = normal(method, save=False)
    if budget is None:
        issued=pd.read_csv(OUT/"coordinated_recovery_cases.csv").set_index(["fault_slot","failed_port"])
    else:
        issued=pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4' and budget==@budget").set_index(["fault_slot","failed_port"])
    out, jobs = [], []
    for slot in (48, 96, 144, 168, 216, 252):
        for failed in range(3):
            row=issued.loc[slot,failed+1]
            mask=tuple(int(row["mask_"+c]) for c in "ABC") if budget is not None else None
            _, route, timings, _, _ = decide_fault("M4",slot,failed,base,override=mask)
            sim = PortRecovery(method, failed, slot, 6, hist, wiring=(route,timings,base[0]))
            result, _ = sim.run()
            event_jobs, n_ack, debt, elapsed = durable_evidence(sim)
            jobs.extend((slot,failed+1,*j) for j in event_jobs)
            reported = issued.loc[slot,failed+1]
            actual = elapsed if debt<=1e-6 and result["interrupted_service_server_s"]<=1.e-6 else 1800.
            expected = reported.last_durable_s if reported.all_restored else 1800.
            out.append((slot,failed+1,len(sim.tasks),n_ack,debt,reported.final_debt_server_s,actual,expected))
    frame = pd.DataFrame(out,columns="slot failed_port tasks jobs_with_ack ledger_debt_server_s model_debt_server_s byte_ledger_completion_s service_model_completion_s".split())
    if max(abs(frame.ledger_debt_server_s-frame.model_debt_server_s))>1e-5 or max(abs(frame.byte_ledger_completion_s-frame.service_model_completion_s))>1e-5:
        raise ArithmeticError("Shard-completion ledger and service state disagree: "+str(frame.to_dict("records")[:2]))
    frame.to_csv(OUT/(prefix+evidence_stem+"_independent_completion.csv"), index=False)
    pd.DataFrame(jobs,columns="slot failed_port job target_server_s at_fault_server_s acked_server_s target_met_s".split()).to_csv(OUT/(prefix+evidence_stem+"_job_acknowledgements.csv"),index=False)

if __name__ == "__main__":
    import sys
    with threadpool_limits(1):
        {"thermal":thermal,"service":service}[sys.argv[1]]()
