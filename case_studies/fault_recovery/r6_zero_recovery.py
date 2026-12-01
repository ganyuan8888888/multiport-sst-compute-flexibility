"""Zero-hot-standby R6 with fixed service commitments and physical checkpoint traffic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import normal
from inputs import OUT
from m4_checkpoint_policy import issued_reservations
from m4_fault_recourse import balance_after_trip
from m4_firm_policy import TAG
from mission_domain_trials import fault_missions
from r6_rack_positions import POLICIES
from rack_transfer import decide_fault,rack_loads
from standby_gang_predecessor import SLOTS
from task_recovery import PortRecovery

MASKS={slot:(0,0,0) for slot in SLOTS}


class ReservedSeats:
    """Select a recovery gang against the reservation calendar issued before isolation."""
    def __init__(self, order):
        self.order=order
        self.forecast={}

    def priority(self,task):
        work=task.target-task.saved
        duration=work/task.job.servers
        if self.order=="work":return (-work,task.due,task.job.index)
        if self.order=="short":return (duration,task.due,task.job.index)
        return (task.due,-task.saved,task.job.index)

    def choose(self,stage,task,possible,free,now):
        stops={}
        for tick in range((int(now//300)+1)*300,int(stage.end),300):
            if tick not in self.forecast:
                self.forecast[tick]=stage.available(tick,commit=False)[0]
        rate=stage.fabric.topology.capacity["checkpoint-io"]
        read_bytes=task.payload_bytes or task.job.payload()*2/14
        required=(task.target-task.saved)/task.job.servers+(read_bytes+task.job.payload())/rate
        for p in possible:
            spans={}
            for k in free[p]:
                spans[k]=next((t-now for t in sorted(self.forecast) if t>now and k not in self.forecast[t][p]),stage.end-now)
            seats=tuple(sorted(spans,key=lambda k:(-spans[k],k))[:task.job.servers])
            # Leave the longest continuously available gangs to other jobs when this one fits.
            run=min(spans[k] for k in seats)
            rank=(run+1e-8>=required,min(run,required),-len({(k>=24,(k%24)//6) for k in seats}),len(free[p]),-p)
            stops[p]=(rank,seats)
        p=max(possible,key=lambda d:stops[d][0])
        return p,stops[p][1]


def emit_mission(method,variant="before"):
    with threadpool_limits(1):
        tag=POLICIES[method];prefix=f"r6_zero_{method}_{variant}"
        args={}
        if method=="M4":
            args=dict(bank_policy=balance_after_trip,checkpoint_plan=issued_reservations)
            if variant!="before":args["placement_factory"]=partial(ReservedSeats,variant)
        cases=fault_missions((tag,),prefix+"_missions.csv",policy=method,rack_masks=MASKS,**args)
        if len(cases)!=18 or not cases.armed_racks.eq(0).all():raise ArithmeticError("Unexpected fault population")
        cases.assign(method=method).to_csv(OUT/(prefix+"_cases.csv"),index=False)
        print(method,variant,round(100*(1-cases.final_debt_server_s.sum()/cases.initial_debt_server_s.sum()),4),flush=True)


def screen():
    foundation=rack_loads(TAG);hist=normal(TAG,save=False)
    trials=[];jobs=[]
    for slot in SLOTS:
        for failed in range(3):
            _,route,held,_,_=decide_fault("M4",slot,failed,foundation,override=MASKS[slot],arm_limit=0)
            post=balance_after_trip(foundation[3],foundation[0],failed,slot,route,held)
            weights=issued_reservations(hist,slot,failed)
            for policy in ("before","deadline","short","work"):
                engine=PortRecovery(TAG,failed,slot,6,hist,wiring=(route,held,foundation[0]),operating_day=post,
                    checkpoint_reservation=weights,recovery_placement=None if policy=="before" else ReservedSeats(policy))
                row,_=engine.run()
                rows=[]
                for t in engine.tasks.values():
                    # Grant all pre-event volatile work, lossless interruption, unlimited fabric, and
                    # full rated per-server speed. Even this relaxation must obey the issued gang start.
                    credit=max(t.initial_saved,t.job.planned_work(engine.start))
                    lead=max(0.,t.release()-engine.start)
                    ideal=lead+max(0.,t.target-credit)/t.job.servers
                    jobs.append(dict(policy=policy,fault_slot=slot,failed_port=failed+1,job=t.job.index,
                        original_release=t.job.release,issued_start=t.job.start_slot,servers=t.job.servers,
                        target=t.target,initial_durable=t.initial_saved,initial_volatile_credit=credit,
                        earliest_ideal_s=ideal,remaining_server_s=max(0.,t.target-t.saved),
                        transferred_GB=t.transferred/1e9,read_completions=t.restarts,
                        interruptions=sum(i==t.job.index and label=="healthy admission" for _,i,label,_ in engine.events)))
                    rows.append(ideal)
                elapsed=row["last_durable_s"] if row["all_restored"] else 1800.
                lower=min(1800.,max(rows,default=0.))
                if lower>elapsed+1e-5:raise ArithmeticError("Compute release bound violated")
                trials.append(dict(row,variant=policy,observed_s=elapsed,ideal_release_bound_s=lower))
    cases=pd.DataFrame(trials)
    cases.to_csv(OUT/"r6_zero_placement_trials.csv",index=False)
    pd.DataFrame(jobs).to_csv(OUT/"r6_zero_recovery_jobs.csv",index=False)
    by=cases.groupby("variant")
    z=by.agg(restored=("all_restored","sum"),elapsed_s=("observed_s","mean"),
        committed=("initial_debt_server_s","sum"),unfinished=("final_debt_server_s","sum"),
        healthy_shortfall=("healthy_due_shortfall_server_s","sum"),transferred_GB=("restored_payload_GB","mean"),
        ideal_release_bound_s=("ideal_release_bound_s","mean")).reset_index()
    z["recovery_pct"]=100*(1-z.unfinished/z.committed)
    z.to_csv(OUT/"r6_zero_placement_summary.csv",index=False);print(z.to_string(index=False),flush=True)
    # Only publish a single rule across all faults; protect the other ports' due work case by case.
    baseline=cases[cases.variant=="before"].set_index(["fault_slot","failed_port"])
    viable=[]
    for v,g in by:
        g=g.set_index(["fault_slot","failed_port"]).reindex(baseline.index)
        if (g.healthy_due_shortfall_server_s<=baseline.healthy_due_shortfall_server_s+1e-7).all() and g.all_restored.sum()>=baseline.all_restored.sum() and g.observed_s.mean()<=baseline.observed_s.mean()+1e-8:
            viable.append(v)
    return z[z.variant.isin(viable)].sort_values(["unfinished","elapsed_s","variant"]).iloc[0].variant


def assemble(selected):
    for phase,version in (("before","before"),("positions",selected)):
        arrays={kind:[] for kind in ("cases","missions")}
        for m in POLICIES:
            variant=version if m=="M4" else "before"
            for kind in arrays:
                frame=pd.read_csv(OUT/f"r6_zero_{m}_{variant}_{kind}.csv",float_precision="round_trip").assign(method=m)
                arrays[kind].append(frame)
        for kind,groups in arrays.items():
            frame=pd.concat(groups,ignore_index=True)
            keys=["method","fault_slot","failed_port"] if kind=="cases" else ["method","slot","port","sec"]
            if frame.duplicated(keys).any() or len(frame)!=(72 if kind=="cases" else 72*120):raise ArithmeticError(kind)
            frame.to_csv(OUT/f"r6_zero_{phase}_{kind}.csv",index=False)
    formal=pd.read_csv(OUT/"r6_zero_positions_cases.csv").query("method=='M4'").set_index(["fault_slot","failed_port"])
    trial=pd.read_csv(OUT/"r6_zero_placement_trials.csv").query("variant==@selected").set_index(formal.index.names).reindex(formal.index)
    for name in ("initial_debt_server_s","final_debt_server_s","last_durable_s","restored_payload_GB","all_restored"):
        np.testing.assert_allclose(formal[name],trial[name],rtol=0,atol=1e-7)
    print("Selected fixed M4 recovery rule",selected,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=("before","iterate","all"),default="all")
    stage=ap.parse_args().stage
    if stage in ("before","all"):
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(emit_mission,POLICIES))
    if stage in ("iterate","all"):
        with threadpool_limits(1):winner=screen()
        if winner!="before":emit_mission("M4",winner)
        assemble(winner)
