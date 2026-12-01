"""Twenty-minute service guarantees, missed branches, and required survivor seats."""
from itertools import product
import numpy as np
import pandas as pd
from inputs import OUT
from recovery import H, HOTMAX, EMAX, actions, njit
from r3_deadline_dispatch import FLAT, TARGET, inverse_bounds, deadline_policy

BRANCHES=tuple(product((0,1),repeat=H))
INF=np.int64(2**60)


@njit(cache=True)
def timed_controller(cap,e0,h0,p0,q0,firm):
    # First preserve the fastest all-branch certificate. Within it, minimize
    # missed final deadlines, then missed target deadlines, then outstanding work.
    size=q0+3*H+1
    shape=(EMAX+1,HOTMAX+1,2,size,H+1,2)
    decisions=np.full((H,EMAX+1,HOTMAX+1,2,size,H+1,2),-1,np.int16)
    nxt=np.full(shape,INF,np.int64)
    for q in range(size):
        for late in (0,1):
            nxt[:,:,:,q,0,late]=int(q>0)*2**44+late*2**35+q*2**19
    for k in range(H-1,-1,-1):
        cur=np.full(shape,INF,np.int64)
        for e in range(EMAX+1):
            for h in range(HOTMAX+1):
                for p in (0,1):
                    for b,m,service,en,hn,pn in actions(e,h,p,cap,0):
                        for reg in range(k+1):
                            available=reg+1
                            minimum=available if k+1==H else 0
                            for n in range(minimum,min(available,max(0,service-1)+1)+1):
                                left=available-n
                                for q in range(q0+3*k+1):
                                    mild=max(0,q+2-service-1+n)
                                    severe=max(0,q+3-max(0,service-1)-1+n)
                                    if k+1>=firm and max(mild,severe)>0:
                                        continue
                                    for late in (0,1):
                                        a=nxt[en,hn,pn,mild,left,int(late or (k+1>=TARGET and mild>0))]
                                        z=nxt[en,min(HOTMAX,hn+1),pn,severe,left,int(late or (k+1>=TARGET and severe>0))]
                                        if max(a,z)==INF:
                                            continue
                                        score=a+z+(mild+severe+2*left)*2**(H-k-1)
                                        if score<cur[e,h,p,q,reg,late]:
                                            cur[e,h,p,q,reg,late]=score
                                            decisions[k,e,h,p,q,reg,late]=(2*b+m)*(H+1)+n
        nxt=cur
    return decisions,nxt[e0,h0,p0,q0,0,0]


def simulate(w,capacity,pre,verify_target_only=False):
    e0,hot,q=round(w.energy_kWh/1.5)-pre,int(w.heat_class),int(w.debt)
    limits=[int(inverse_bounds(capacity,d,True)[e0,hot,pre]) for d in range(1,H+1)]
    firm=next((k for k,limit in enumerate(limits,1) if q<=limit),H+1)
    if pre and not any(b==0 and m==1 for b,m,*_ in actions(e0+1,hot,0,capacity,0)):
        raise ArithmeticError("Inadmissible prepared migration")
    if verify_target_only and firm>TARGET:
        raise ArithmeticError("Insufficient designed capacity")
    # This forward AND/OR oracle does not use predecessor bounds or policy scores.
    for d in {TARGET,H,min(firm,H),max(1,min(H,firm-1))}:
        check=deadline_policy(capacity,d,True)
        if check(0,e0,hot,pre,q,0)[0]!=(q<=limits[d-1]):
            raise ArithmeticError("Deadline predecessor differs from independent forward search")
        check.cache_clear()
    policy,score=timed_controller(capacity,e0,hot,pre,q,firm)
    tests=[]
    for path in BRANCHES:
        e,h,p,owed,reg,late=e0,hot,pre,q,0,0
        last=0 if owed else -1
        total_regular=0;peak=0
        for k,shock in enumerate(path):
            code=int(policy[k,e,h,p,owed,reg,late])
            if code<0:
                raise ArithmeticError("No causal control on a reachable branch")
            bm,n=divmod(code,H+1);b,m=divmod(bm,2)
            capacity_now=max(0,max(0,capacity-h//2)+2*b+2*p-shock)+1
            if b+m>e or h+b-int(b==0)>HOTMAX or n>reg+1 or n>capacity_now:
                raise ArithmeticError("Exceeded an energy, heat or service budget")
            owed=max(0,owed+2+shock-(capacity_now-n))
            reg+=1-n;total_regular+=n;peak=max(peak,reg)
            e-=b+m;h=min(HOTMAX,max(0,h+b-int(b==0))+shock);p=m
            if owed:
                last=k+1
                late=int(late or k+1>=TARGET)
        if reg or total_regular!=H:
            raise ArithmeticError("Ordinary training work not repaid")
        clock=np.nan if owed else 5*(last+1)
        tests.append(dict(path="".join(map(str,path)),clearance_min=clock,end_critical=owed,end_training=reg,
                          training_completed=total_regular,max_training_pending=peak,by_target=bool(not late and not owed)))
    misses=sum(x["end_critical"]>0 for x in tests)
    late=sum(not x["by_target"] for x in tests)
    if score>=INF or score//2**44!=misses or score%2**44//2**35!=late:
        raise ArithmeticError("Independent 64-branch replay contradicts the control costs")
    observed=np.sort([np.inf if pd.isna(x["clearance_min"]) else x["clearance_min"] for x in tests])
    if (firm<=H)!=(misses==0) or (not misses and observed[-1]!=5*firm) or (q<=limits[TARGET-1])!=(late==0):
        raise ArithmeticError("Predicted and observed worst restoration differ")
    row=dict(state=w.state,failed_port=w.failed_port,capacity=capacity,prelaunch=pre,preparation_kWh=1.5*pre,
             debt=q,margin20=limits[TARGET-1]-q,margin30=limits[-1]-q,by20=64-late,by30=64-misses,
             p50_min=observed[31],worst_min=observed[-1] if not misses else np.nan)
    return row,tests


def run():
    states=pd.read_csv(OUT/"explicit_recovery_witnesses.csv")
    profiles=pd.read_csv(OUT/"r3_headroom_profiles.csv")
    metrics=[];replays=[];designs=[];projections=[]
    for w in states.itertuples():
        cap=int(w.capacity);e=round(w.energy_kWh/1.5);h=int(w.heat_class)
        attempts=[simulate(w,cap,p) for p in (0,1) if p<=e]
        def ranking(a):
            row=a[0]
            return (-row["by30"],row["worst_min"] if pd.notna(row["worst_min"]) else np.inf,
                    -row["by20"],row["p50_min"],row["prelaunch"])
        best,paths=min(attempts,key=ranking)
        p=best["prelaunch"]
        base=best["margin30"]+w.debt
        for label,C,E,T in (("capacity_relief",cap+1,e-p,h),("energy_relief",cap,min(EMAX,e+1)-p,h),
                            ("cooling_relief",cap,e-p,max(0,h-1))):
            best[label]=int(inverse_bounds(C,H,True)[E,T,p])-base
        metrics.append(best)
        replays.extend(dict(state=w.state,**x) for x in paths)
        options=[(C,stage) for C in range(cap,11) for stage in (0,1) if stage<=e and
                 w.debt<=inverse_bounds(C,TARGET,True)[e-stage,h,stage]]
        if options:
            C=min(x[0] for x in options)
            design,design_paths=min([simulate(w,C,stage,verify_target_only=True) for c,stage in options if c==C],key=ranking)
            p_design=int(design["prelaunch"])
            for label,cs,es,hs in (("capacity_relief",C+1,e-p_design,h),("energy_relief",C,min(EMAX,e+1)-p_design,h),
                                   ("cooling_relief",C,e-p_design,max(0,h-1))):
                design[label]=int(inverse_bounds(cs,H,True)[es,hs,p_design])-(design["margin30"]+w.debt)
            designs.append(dict(base_capacity=cap,needed_capacity=C,extra_healthy_seats=2*(C-cap),**design))
            replays.extend(dict(state=w.state,design=True,**x) for x in design_paths)
        else:
            designs.append(dict(state=w.state,base_capacity=cap,needed_capacity=np.nan,extra_healthy_seats=np.nan))
        for slot,g in profiles[profiles.state==w.state].groupby("slot"):
            g=g.sort_values("step")
            if list(g.step)!=list(range(1,H+1)) or g.schedule.nunique()!=1:
                raise ArithmeticError("Unmatched survivor headroom profile")
            increments=tuple(map(int,g.capacity_gain))
            bound=int(inverse_bounds(cap,TARGET,True,increments)[e-p,h,p])
            oracle=deadline_policy(cap,TARGET,True,capacity_changes=increments)
            feasible=oracle(0,e-p,h,p,int(w.debt),0)[0];oracle.cache_clear()
            if (w.debt<=bound)!=feasible:
                raise ArithmeticError("Projected plan and forward oracle disagree")
            projections.append(dict(state=w.state,slot=slot,schedule=g.schedule.iloc[0],debt=w.debt,max_debt_20=bound,
                                    deadline20=feasible,shortfall=max(0,int(w.debt)-bound)))
    paths=pd.DataFrame(replays)
    paths["design"]=paths["design"].eq(True)
    paths.to_csv(OUT/"r3_20_path_replay.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"r3_20_metrics.csv",index=False)
    pd.DataFrame(designs).to_csv(OUT/"r3_20_reserve_designs.csv",index=False)
    pd.DataFrame(projections).to_csv(OUT/"r3_20_projected_windows.csv",index=False)


def issued_trials():
    from r3_recovery_validation import SLOTS
    before=pd.read_csv(OUT/"r3_20_metrics.csv").set_index("state")
    options=pd.read_csv(OUT/"r3_20_reserve_designs.csv").set_index("state")
    checks=pd.read_csv(OUT/"r3_retained_seat_checks.csv")
    paths=pd.read_csv(OUT/"r3_20_path_replay.csv",dtype={"path":str})
    rows=[];all_paths=[]
    for state,original in before.iterrows():
        design=options.loc[state]
        event=checks[checks.failed_port==original.failed_port]
        if set(event.slot)!=set(SLOTS) or len(event)!=len(SLOTS):
            raise ArithmeticError("Missing retained-seat test window")
        use_design=bool(pd.notna(design.needed_capacity) and event.verified.all() and
                        event.needed_seats.ge(design.extra_healthy_seats).all())
        chosen=design.copy() if use_design else original.copy()
        chosen["extra_healthy_seats"]=int(design.extra_healthy_seats) if use_design else 0
        chosen["original_margin20"]=int(original.margin20)
        chosen["original_by20"]=int(original.by20)
        chosen["state"]=state
        rows.append(chosen)
        all_paths.append(paths[(paths.state==state)&(paths.design==use_design)])
    return pd.DataFrame(rows).reset_index(drop=True),pd.concat(all_paths,ignore_index=True)


if __name__=="__main__":
    run()
