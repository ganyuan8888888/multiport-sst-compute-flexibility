"""Meter a local-in-time voltage correction on the issued M4 active schedules."""
from study_paths import CONFIG
import json
from functools import partial
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from historical_daily_optimization import grid_control
from inputs import OUT
from mission_operating_atlas import background_records, complex_radial
from r7_online_models import radial
from r7_paired_days import DatedExperiment, DEST, feeder, project
from r7_safety_replay import write_table


def excess(v, amps):
    return np.maximum.reduce([np.zeros(len(v)), .95-v[:,1:].min(1), v[:,1:].max(1)-1.05,
                              amps.max(1)/300.-1.])


def correct(p, q, bp, bq, node, source, solver):
    v, amps, _ = solver(bq,bp,p,q,node)
    start = excess(v,amps)
    live = start>0.
    result = q.copy()
    if live.any():
        power, active, reactive = p[live], bp[live], bq[live]
        original = q[live]
        best = original.copy()
        score = start[live].copy()
        for sign in (1.,-1.):
            limit,_,_ = project(power,np.full(len(power),sign*1250.*1.05),active,reactive,node,solver)
            for fraction in np.linspace(0.125,1.,8):
                candidate = original + fraction*(limit-original)
                vc,ic,_=solver(reactive,active,power,candidate,node)
                supported = np.hypot(power,candidate)<=1250.*vc[:,node-1]+1e-7
                error = excess(vc,ic)
                improved = supported & ((error<score) | ((error==score)&
                              (abs(candidate-original)<abs(best-original))))
                best[improved]=candidate[improved]
                score[improved]=error[improved]
        result[live]=best
    v2,i2,_=complex_radial(bq,bp,p,result,node,source_pu=source)
    if ((excess(v2,i2)>start+1e-9).any() or
        np.max(np.hypot(p,result)-1250.*v2[:,node-1])>1e-6 or not np.array_equal(q[~live],result[~live])):
        raise ArithmeticError("The candidate worsened a slot, exceeded its current rating, or changed a safe command.")
    return result,v2,i2


def run():
    with threadpool_limits(1):
        exp=DatedExperiment(compiled=True)
        p0, request, node, *_=exp.fixed("M4")
        grid=pd.read_csv(OUT/"r7_safety_source_levels.csv").query("method=='M4'").set_index(["group","date","source_pu"])
        levels=json.loads((CONFIG / "revision_comparison_protocol.json").read_text("utf8"))["combined_pressure"]["levels"]
        rows=[]; changed=[]
        for date,bp,bq in background_records():
            with np.load(DEST/(date+"_M4")/"decision.npz") as saved:
                for group,p in [("settled",p0),("reoptimized",saved["site_kW"])]:
                    for level in levels:
                        source=level["feeder_pu"]
                        solver=partial(radial,source_pu=source)
                        if group=="settled":
                            q,v,amps=project(p,request,bp,bq,node,solver)
                        else:
                            q,v,amps=grid_control(p,bp,bq,node,solver)
                        key=(group,date,source)
                        previous=grid.loc[key]
                        before=feeder(v,amps)
                        np.testing.assert_allclose(before["v_min"],previous.v_min,atol=2e-9)
                        actual,v2,i2=correct(p,q,bp,bq,node,source,solver)
                        after=feeder(v2,i2)
                        before_mask=excess(v,amps)>0
                        after_mask=excess(v2,i2)>0
                        if np.any(after_mask&~before_mask) or previous.unavoidable_slots>after_mask.sum():
                            raise ArithmeticError(("Unrealizable voltage improvement",key))
                        changed.append(pd.DataFrame(dict(date=date,group=group,source_pu=source,
                                slot=np.flatnonzero(before_mask),active_kW=p[before_mask],
                                before_kvar=q[before_mask],after_kvar=actual[before_mask],
                                before_v_min=v[before_mask,1:].min(axis=1),after_v_min=v2[before_mask,1:].min(axis=1),
                                before_excess=excess(v,amps)[before_mask],after_excess=excess(v2,i2)[before_mask])))
                        rows.append(dict(date=date,group=group,source_pu=source,old_violation=before["safety_violation"],
                                 new_violation=after["safety_violation"],old_minutes=5*int(before_mask.sum()),
                                 new_minutes=5*int(after_mask.sum()),unavoidable_slots=previous.unavoidable_slots,
                                 minimum_pu=after["v_min"],peak_branch_A=after["branch_max_A"]))
        measured=pd.DataFrame(rows)
        if len(measured)!=180 or measured.duplicated(["date","group","source_pu"]).any():
            raise ArithmeticError("Missing matched M4 source result")
        write_table(measured,"reactive_response")
        write_table(pd.concat(changed,ignore_index=True),"reactive_actions")
        print(measured.groupby(["source_pu","group"])[["old_violation","new_violation","old_minutes","new_minutes"]].sum().to_string())


if __name__=="__main__":
    run()
