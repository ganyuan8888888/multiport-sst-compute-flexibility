"""One pre-fault day plan for every outage, with task-derived survivor occupancy."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from checkpoints import normal
from dispatch import Rows
from inputs import OUT
from r3_deadline_dispatch import TARGET
from r3_prefault_timing import replay_timing
from r3_recovery_validation import CASES, SLOTS
from recovery import H

TAG="M4R3SurvivorHeadroom"


def plan_headroom(history,advance_only=False):
    jobs,_,ledger=history
    with np.load(OUT/("day_"+CASES["M4"]+".npz")) as f:
        seats=f["seats"]
    with np.load(OUT/"day_input.npz") as f:
        inference=f["inference"]
    training=seats-inference
    nt=len(seats)
    cutoffs=sorted({(t+d)*300 for t in SLOTS for d in (0,H)})
    rows=Rows()
    options={}; occupied=defaultdict(list); movement=[]
    for job in jobs:
        cuts=[time for time in cutoffs if time>=job.release*300 and time<=(job.start_slot+job.duration+job.slack+1)*300]
        last=min(nt-job.duration,job.release+job.slack)
        if advance_only:
            last=min(last,job.start_slot)
        for stop in cuts:
            due=ledger.at(job.index,stop)[0]
            if due:
                ack=next(time for time,value in zip(ledger.times[job.index],ledger.work[job.index]) if value>=due-1e-6)
                last=min(last,job.start_slot+int(np.floor((stop-ack)/300)))
        affected=any(job.release<t+H and last+job.duration>t for t in SLOTS)
        starts=np.arange(job.release,last+1) if affected else np.array([job.start_slot])
        if job.start_slot not in starts:
            raise ArithmeticError("Original job plan excluded from its own service envelope")
        cols=np.arange(len(movement),len(movement)+len(starts))
        movement.extend(abs(starts-job.start_slot))
        options[job.index]=cols,starts
        rows.add(cols,np.ones(len(cols)),1.,1.)
        for col,start in zip(cols,starts):
            for tick in range(start,start+job.duration):
                occupied[tick,job.port].append((int(col),job.servers))
    for (tick,p),terms in occupied.items():
        cols,loads=zip(*terms)
        rows.add(cols,loads,-np.inf,24-inference[tick,p])
    n=len(movement)
    windows=[]
    for t in SLOTS:
        for fail in range(3):
            coeff=defaultdict(int); before=0
            for k in range(H):
                terms=defaultdict(int)
                ports=[p for p in range(3) if p!=fail]
                original=sum(training[t+k,p] for p in ports)
                for p in ports:
                    for col,count in occupied[t+k,p]:
                        terms[col]+=count
                # A common guaranteed pointwise gain never relies on a later
                # overload that the abstract survivor model fails to represent.
                rows.add(list(terms),list(terms.values()),-np.inf,original)
                if k<TARGET:
                    before+=original
                    for col,count in terms.items():
                        coeff[col]+=count
            rows.add([*coeff,n],[*coeff.values(),1.],-np.inf,before)
            windows.append(coeff)
    bounds=Bounds(np.zeros(n+1),np.r_[np.ones(n),np.inf])
    def solve(obj):
        sol=milp(obj,integrality=np.r_[np.ones(n),0],bounds=bounds,
                 constraints=LinearConstraint(rows.mat(n+1),rows.l,rows.h),options={"mip_rel_gap":0.})
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol
    first=np.zeros(n+1);first[n]=-1.
    gain=round(-solve(first).fun)
    rows.add([n],[1],gain,np.inf)
    secondary=np.r_[np.asarray(movement,dtype=float),0.]
    # After maximizing the worst window, maximize summed headroom, then
    # minimize total change in starts. The multiplier dominates any movement.
    scale=1+sum(j.slack for j in jobs)
    for coeff in windows:
        for col,count in coeff.items():
            secondary[col]+=scale*count
    solution=solve(secondary)
    plan=[]
    for j in jobs:
        cols,starts=options[j.index]
        plan.append((j.index,j.port,int(starts[np.argmax(solution.x[cols])])))
    return np.array(plan),gain


def run():
    history=normal(CASES["M4"],save=False)
    selected=None
    trials=[]
    for label,advance_only in (("all_moves",False),("advance_only",True)):
        plan,min_gain=plan_headroom(history,advance_only)
        name=TAG+label
        stem="r3_headroom_"+label
        replay_timing(plan,np.nan,history,name,stem)
        events=pd.read_csv(OUT/(stem+"_events.csv"))
        safe=bool(len(events)==18 and events.complete.all() and events.debt.le(1e-6).all()
                  and events.healthy_shortfall.le(1e-6).all() and events.healthy_original_debt.le(1e-6).all()
                  and events.inference_shortfall.le(1e-6).all() and events.min_grid_voltage.min()>=.95
                  and events.max_grid_voltage.max()<=1.05 and events.min_decay.min()>0.)
        trials.append(dict(policy=label,all_commitments=safe,complete=int(events.complete.sum()),
                           healthy_debt_max=max(events.healthy_original_debt.max(),events.healthy_shortfall.max()),
                           worst_completed_s=events.elapsed_s.max(),min_gain_seat_slots=min_gain))
        if safe and (selected is None or events.elapsed_s.max()<selected[0]):
            selected=(events.elapsed_s.max(),name,min_gain)
    pd.DataFrame(trials).to_csv(OUT/"r3_headroom_trials.csv",index=False)
    origin=CASES["M4"]
    _,source,min_gain=selected if selected else (None,origin,0)
    with np.load(OUT/("day_"+CASES["M4"]+".npz")) as f:
        old=f["seats"]
    with np.load(OUT/("day_"+source+".npz")) as f:
        new=f["seats"]
    states=pd.read_csv(OUT/"explicit_recovery_witnesses.csv")
    records=[]
    for w in states.itertuples():
        survivor=np.arange(3)!=w.failed_port-1
        for t in SLOTS:
            for k in range(H):
                before=int(sum(old[t+k,survivor]));after=int(sum(new[t+k,survivor]))
                if after>before:
                    raise ArithmeticError("Healthy occupancy increased despite the pointwise constraint")
                # snapshot() maps spare seat pairs to a capacity capped at ten.
                # Use only whole pairs freed, including when the reference has
                # an odd seat. Keep the synthetic witness coordinate distinct
                # from the operating-day snapshot.
                gain=min(10-w.capacity,(before-after)//2)
                records.append(dict(state=w.state,slot=t,failed_port=w.failed_port,step=k+1,schedule=source,old_healthy_seats=before,
                                    new_healthy_seats=after,capacity_gain=gain,min_gain_seat_slots=min_gain))
    pd.DataFrame(records).to_csv(OUT/"r3_headroom_profiles.csv",index=False)


if __name__=="__main__":
    run()
