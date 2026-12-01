"""Retest earlier critical checkpoints under the same 390 jobs, rack locations and physical fabric."""
import numpy as np
import pandas as pd
from collections import defaultdict
from threadpoolctl import threadpool_limits
from inputs import OUT, DT
from dispatch import base, profiles, replay_day
from requalified_normal import actual_power, standing_power
from m4_dispatch_refinement import POLICY as ROOT_POLICY
from m4_checkpoint_policy import issued_reservations
from m4_checkpoint_service import lower_bound,last_writes
from m4_fault_recourse import masks_from
from rack_transfer import rack_loads,decide_fault
from task_recovery import PortRecovery
from fabric import DirectedTopology
from checkpoints import read_plan,normal
from standby_gang_predecessor import SLOTS
from m4_service_frontier import physics
from commutation_losses import Curves
from preventive_voltage_response import derive_floors,verify_endpoints


def pack(jobs,plan,src,inference,price,active,rule,protected=(),check_recovery=False):
    # Every endpoint belongs to the announced workload. Only earlier starts on
    # the same physical port are eligible; service phases and payload stay fixed.
    seats=src["seats"].copy()
    loads=src["load"].copy()
    if check_recovery:
        from r5_training_admission import admissible
        pending=src["pending"].copy()
        if not admissible(seats,pending,inference):
            raise ArithmeticError("Integer schedule failed recovery admission before retiming")
    updates=plan.copy()
    from dataclasses import replace
    original_jobs=read_plan(ROOT_POLICY)
    by_id=[replace(original_jobs[int(j)],port=int(p),start_slot=int(t)) for j,p,t in plan]
    used=np.zeros(288)
    def writes(task,t):
        return np.array([t+k for k in range(task.duration) if (k+1)%task.checkpoint_slots==0 or k==task.duration-1],int)
    for task in by_id:
        used[writes(task,task.start_slot)]+=task.payload()/1e9
    order=sorted(by_id,key=lambda a:(-a.payload(),-a.duration,a.release,a.index))
    for task in order:
        j=task.index;p=task.port;start=task.start_slot;n=task.servers;duration=task.duration
        if start==task.release:continue
        oldslice=slice(start,start+duration)
        activity,rollback=profiles(jobs.iloc[j])
        profile=activity*active[p]*n
        seats[oldslice,p]-=n;loads[oldslice,p]-=profile
        if check_recovery:pending[oldslice,p]-=rollback*n
        original=writes(task,start);size=task.payload()/1e9;used[original]-=size
        def price_work(t):return np.dot(price[t:t+duration],profile)*DT/1000.+.005*(t-task.release)*n
        def congestion(ws):return np.sum(2.*size*used[ws]+size**2)
        prev_price=price_work(start);prev_stress=np.max(src["load"][:,p]-src["battery"][:,p]);prev_con=congestion(original)
        feasible=[]
        for t in range(task.release,start+1):
            if t!=start and any(t<s+6 and start+duration>s-1 for s in protected):continue
            q=slice(t,t+duration)
            if np.max(seats[q,p]+n)>24:continue
            fee=price_work(t);load_peak=(loads[q,p]+profile-src["battery"][q,p]).max()
            net_queue=congestion(writes(task,t))
            if t!=start and (fee>prev_price+1e-9 or load_peak>prev_stress+1e-9):continue
            if rule=="network" and t!=start and net_queue>prev_con+1e-6:continue
            if check_recovery and t!=start:
                proposed=seats[q].copy();claims=pending[q].copy()
                proposed[:,p]+=n;claims[:,p]+=rollback*n
                if not admissible(proposed,claims,inference[q]):continue
            objective=(fee,t,net_queue) if rule=="bill" else (net_queue,t,fee)
            feasible.append((objective,t))
        chosen=min(feasible)[1]
        dest=slice(chosen,chosen+duration);seats[dest,p]+=n;loads[dest,p]+=profile
        if check_recovery:pending[dest,p]+=rollback*n
        used[writes(task,chosen)]+=size;updates[j,2]=chosen
    if np.min(seats-inference)<0 or np.max(seats)>24:raise ArithmeticError("Retiming invalidated inference reservations")
    if check_recovery and not admissible(seats,pending,inference):
        raise ArithmeticError("Retimed jobs fail the recovery predecessor")
    return updates


def claims(ledger, start, port):
    end=start+1800.
    amounts={}
    for task in ledger.jobs:
        if task.port!=port:continue
        due=ledger.at(task.index,end)[0]
        saved=ledger.at(task.index,start)[0]
        if due>saved+1e-8:amounts[task.index]=(due,due-saved)
    return amounts


def run():
    inputs=base();jobs,context,idle,active=inputs
    src=dict(np.load(OUT/f"day_{ROOT_POLICY}.npz"));plan=np.load(OUT/f"assign_{ROOT_POLICY}.npz")["plan"]
    base_history=normal(ROOT_POLICY,save=False)
    masks=masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")
    fabric=DirectedTopology.cluster()
    standing=standing_power()
    reports=[];events=[];claim_rows=[]
    for rule in ("issued","bill","network"):
        tag=ROOT_POLICY if rule=="issued" else "M4earlier"+rule.title()
        if rule!="issued":
            proposed=pack(jobs,plan,src,context["inference"],context["price"],active,rule)
            np.savez_compressed(OUT/f"assign_{tag}.npz",plan=proposed)
            day=replay_day("M4",proposed,(src["battery"],src["energy"]),destination=OUT/f"day_{tag}.npz")
        else:proposed=plan;day=src
        prediction=physics(day["load"],day["battery"],Curves())
        l,tj,dam,decay=prediction;p=(day["load"]-day["battery"]).sum(1)+l
        pay=DT*p@context["price"]/1000.
        try:
            _,hot=derive_floors(day,context["inference"])
            cert=verify_endpoints(day,context["inference"],day["battery"],day["energy"],hot)
            safe=bool((cert.recovery_slack>=0).all() and cert.winding_headroom_A.min()>=0 and
                      cert.phase_headroom_rad.min()>=0 and cert.decay_bound_s.min()>=6 and cert.peak_junction_bound_C.max()<=88)
        except ValueError:safe=False
        history=base_history if rule=="issued" else normal(tag,save=False)
        foundation=rack_loads(tag)
        for slot in SLOTS:
            for port in range(3):
                start=slot*300.
                before=claims(base_history[2],start,port);after=claims(history[2],start,port)
                lost=0.;reduced=0.
                for j,values in before.items():
                    target,inc=after.get(j,(history[2].at(j,start+1800.)[0],0.))
                    deficit=max(0.,values[0]-target);smaller=max(0.,values[1]-inc)
                    lost+=deficit;reduced+=smaller
                    claim_rows.append((rule,slot,port+1,j,*values,target,inc,deficit,smaller))
                arm,route,held,_,_=decide_fault("M4",slot,port,foundation,override=masks[slot])
                rec=PortRecovery(tag,port,slot,6,history,wiring=(route,held,foundation[0]),
                                 checkpoint_reservation=issued_reservations(history,slot,port)).run()[0]
                floor=lower_bound(last_writes(history,slot,port),fabric,slot)
                events.append(dict(rec,variant=rule,floor_s=floor,total_target_deficit=lost,within_window_deficit=reduced))
        group=pd.DataFrame([row for row in events if row["variant"]==rule])
        row=dict(variant=rule,changed_starts=int((proposed[:,2]!=plan[:,2]).sum()),total_jobs=len(plan),
                 full_service_server_slots=day["saved"].sum(),certificate=safe,all_restored=int(group.all_restored.sum()),
                 mean_recovery_s=np.where(group.all_restored,group.last_durable_s,1800.).mean(),
                 latest_target_deficit=group.total_target_deficit.sum(),in_window_deficit=group.within_window_deficit.sum(),
                 max_healthy_shortfall=group.healthy_due_shortfall_server_s.max(),recovery_floor_s=group.floor_s.mean(),
                 purchase_without_standby_USD=pay,bill_without_standby_USD=pay+sum(day["fees"][1:4]),
                 flexibility_kWh=DT*np.maximum(standing-p,0.).sum(),ramp_kW=np.percentile(abs(np.diff(p)),95.),
                 current_A=np.max(abs(day["load"]-day["battery"]))/.8,decay_s=decay,peak_C=tj.max(),damage_x1e4=dam.sum()*1e4)
        reports.append(row);print(row,flush=True)
    pd.DataFrame(reports).to_csv(OUT/"m4_retiming_trials.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"m4_retiming_outages.csv",index=False)
    pd.DataFrame(claim_rows,columns="variant slot failed_port job original_target original_in_window new_target new_in_window target_deficit in_window_deficit".split()).to_csv(OUT/"m4_retiming_service_promises.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):run()
