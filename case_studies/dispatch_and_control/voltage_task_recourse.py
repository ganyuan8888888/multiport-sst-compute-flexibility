"""Joint gang relocation and storage recourse on physically recoverable voltage slots.

All methods receive the same import-cap forecast and optional job retiming. Only M4
uses its original inverse viability constraints. Its candidate must additionally
pass all 864 slot/fault state tests after the nonlinear electrothermal replay.
"""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dispatch import assignment,base
from certified_job_dispatch import GangCatalog
from voltage_limit_study import METHODS,trajectory,schedule
from inputs import OUT
from network import background

def run(issued=False):
    from requalified_normal import CASES
    prefix="issued_" if issued else ""
    proof=pd.read_csv(OUT/(prefix+"feeder_unavoidable_voltage.csv"))
    old=pd.read_csv(OUT/(prefix+"feeder_duration_dispatch.csv"))
    native=old.groupby("slot").voltage_violation.max().to_numpy(dtype=bool)
    candidates=np.flatnonzero(native&~proof.necessarily_violated)
    caps=proof.secure_import_cap_kW.to_numpy()
    if len(candidates)>6:raise ArithmeticError("Opportunity screen too large for exact subset enumeration")
    bg=background();jobs,di,_,_=base();decisions=[];rows=[];plans={}
    for method in METHODS:
        m="M4" if method==METHODS[-1] else method
        policy=CASES[m] if issued else method
        d=np.load(OUT/f"day_{policy}.npz");base_plan=np.load(OUT/f"assign_{policy}.npz")["plan"]
        entry=old[old.method==m].sort_values("slot").copy()
        outer=GangCatalog(base_plan);lookup={(c.job,c.port,c.start):c.index for c in outer.choices}
        loss=d["pg"]-(d["load"]-d["battery"]).sum(1)
        best=(int(entry.voltage_violation.sum()),np.maximum(.95-entry.minimum_pu,0.).sum())
        selected=entry;chosen=base_plan;chosen_battery=None;chosen_energy=None
        if issued:
            with np.load(OUT/"issued_feeder_duration_actions.npz") as fixed:
                chosen_battery=fixed[m+"_battery"];chosen_energy=fixed[m+"_energy"]
        for count in range(len(candidates),0,-1):
            for sub in combinations(candidates,count):
                # At full simultaneous discharge the measured loss is a few kW.
                # Twelve kW is a common conservative allocation; the actual
                # nonlinear losses are used to accept or reject every trajectory.
                limits={int(t):float(caps[t]+300.-12.) for t in sub}
                tag="Tasks "+",".join(map(str,sub))
                with TemporaryDirectory() as td:
                    try:plan=assignment(m,output_file=Path(td)/"candidate.npz",budget_s=45.,
                                        site_power_caps=limits,starting_plan=base_plan)
                    except RuntimeError as err:
                        rows.append((m,tag,"no MILP incumbent",np.nan,np.nan,np.nan,str(err)));continue
                _,load,seats,pending,*_=outer.decode([lookup[tuple(x)] for x in plan])
                if any(load[t].sum()>lim+1e-6 for t,lim in limits.items()):raise ArithmeticError("Task power cutoff")
                if len(plan)!=len(jobs):raise ArithmeticError("Incomplete task allocation")
                estimate=loss.copy()
                for k in range(3):
                    bat,energy,_=schedule(load,di["price"],caps,43. if m=="M4" else 28.,estimate+1.)
                    frame,estimate,score=trajectory(method,tag,load,bat,energy,d["q"],bg,di["price"],seats,pending,di["inference"],issued=issued)
                    frame["method"]=m
                    if ((frame.voltage_violation==0)&proof.necessarily_violated).any():raise ArithmeticError("Voltage ceiling contradiction")
                    rank=score[1:3]
                    rows.append((m,tag+" / "+str(k+1),"rejected" if score[0] else "feasible",
                            5*score[1],rank[1]/12,int(np.any(plan!=base_plan,axis=1).sum()),""))
                    if not score[0] and rank<best:
                        best=rank;selected=frame;chosen=plan;chosen_battery=bat;chosen_energy=energy
                    if not score[0] and best[0]==int(proof.necessarily_violated.sum()):break
                if best[0]==int(proof.necessarily_violated.sum()):break
            if best[0]==int(proof.necessarily_violated.sum()):break
        decisions.append(selected);plans[m+"_jobs"]=chosen
        if chosen_battery is not None:
            plans[m+"_battery"]=chosen_battery;plans[m+"_energy"]=chosen_energy
        print(m,"verified violation duration",int(best[0])*5,"min",flush=True)
    pd.concat(decisions).to_csv(OUT/(prefix+"feeder_job_duration_dispatch.csv"),index=False)
    pd.DataFrame(rows,columns="method candidate status violation_min integrated_violation_puh changed_jobs message".split()).to_csv(OUT/(prefix+"feeder_job_recourse_trials.csv"),index=False)
    np.savez_compressed(OUT/(prefix+"feeder_job_recourse_actions.npz"),**plans)

if __name__=="__main__":
    with threadpool_limits(1):run()
