"""Recovery priority with a common, explicitly repayable training-service reservation."""
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from inputs import OUT
from recovery import H, HOTMAX, EMAX, actions, njit

# In this paired experiment one existing background service quantum is due each
# slot under the original dispatch. Its six releases and its final deadline are
# identical for both policies. No work is executable before its release.
RESERVED = 1
TARGET = 4
FLAT = (0,) * H


@njit(cache=True)
def inverse_table(capacity, deadline, flexible, capacity_changes):
    # Integer Bellman predecessor, independent of the forward policy search.
    tab=np.full((H+1,EMAX+1,HOTMAX+1,2,H+1),-1,np.int64)
    tab[H,:,:,:,0]=0
    for k in range(H-1,-1,-1):
        for energy in range(EMAX+1):
            for heat in range(HOTMAX+1):
                for pipe in range(2):
                    for backlog in range(k+1):
                        received=backlog+RESERVED
                        for b,m,v,en,hn,pn in actions(energy,heat,pipe,capacity+capacity_changes[k],0):
                            first=received if k+1==H or not flexible else 0
                            for served in range(first,min(received,max(0,v-1)+RESERVED)+1):
                                left=received-served
                                mild=tab[k+1,en,hn,pn,left]
                                severe=tab[k+1,en,min(HOTMAX,hn+1),pn,left]
                                if min(mild,severe)<0:
                                    continue
                                if k+1>=deadline:
                                    mild=severe=0
                                net=RESERVED-served
                                limit=min(mild+v+net-2,severe+max(0,v-1)+net-3)
                                tab[k,energy,heat,pipe,backlog]=max(tab[k,energy,heat,pipe,backlog],limit)
    return tab[0,:,:,:,0].copy()


@lru_cache(None)
def inverse_bounds(capacity,deadline,flexible,capacity_changes=FLAT):
    return inverse_table(capacity,deadline,flexible,capacity_changes)


def deadline_policy(capacity, deadline, flexible, favor_service=False, capacity_changes=FLAT):
    @lru_cache(None)
    def choices(k,energy,heat,pipe):
        return tuple(actions(energy,heat,pipe,capacity+capacity_changes[k],0))

    @lru_cache(None)
    def feasible(k, energy, heat, pipe, critical, training):
        if k == H:
            return (critical == 0 and training == 0), None
        best_score, best_action = None, None
        for b,m,service,en,hn,pn in choices(k,energy,heat,pipe):
            available = training + RESERVED
            must_run = available if k+1==H or not flexible else 0
            for train_now in range(must_run, min(available,max(0,service-1)+RESERVED)+1):
                children = []
                for shock in (0,1):
                    rate = max(0,service-shock) + RESERVED - train_now
                    debt = max(0,critical + 2 + shock - rate)
                    if k+1>=deadline and debt>0:
                        break
                    child = (k+1,en,min(HOTMAX,hn+shock),pn,debt,available-train_now)
                    if not feasible(*child)[0]:
                        break
                    children.append(child)
                if len(children)==2:
                    if not favor_service:
                        return True,(b,m,train_now)
                    debts = [child[-2] for child in children]
                    score = (max(debts),sum(debts),available-train_now,b+m,m,b)
                    if best_score is None or score<best_score:
                        best_score, best_action = score,(b,m,train_now)
        return best_action is not None,best_action
    return feasible


def horizon_margin(capacity, energy, heat, pipe, flexible,capacity_changes=FLAT,deadline=H):
    model=deadline_policy(capacity,deadline,flexible,capacity_changes=capacity_changes)
    lo,hi=-1,H*(capacity+max(capacity_changes)+8)+1
    while hi-lo>1:
        mid=(lo+hi)//2
        if model(0,energy,heat,pipe,mid,0)[0]:
            lo=mid
        else:
            hi=mid
    model.cache_clear()
    if lo!=int(inverse_bounds(capacity,deadline,flexible,capacity_changes)[energy,heat,pipe]):
        raise ArithmeticError("Independent backward margin disagrees with forward search")
    return lo


def test_deadlines():
    states = pd.read_csv(OUT/"explicit_recovery_witnesses.csv")
    former = pd.read_csv(OUT/"r3_paired_paths.csv",dtype={"path":str})
    rows, paths = [], []
    for w in states.itertuples():
        cap = int(w.capacity)
        initial = (0,round(w.energy_kWh/1.5),int(w.heat_class),0,int(w.debt),0)
        for variant in ("fixed","flexible","prepared"):
            flexible = variant!="fixed"
            step0,e0,heat,_,q0,training0=initial
            prelaunch = 0
            # A single paid transfer is authorized at the preceding slot only
            # when ordinary task retiming alone cannot certify the target.
            if variant=="prepared" and e0>0:
                gain=next((d for d in range(1,H+1) if q0<=inverse_bounds(cap,d,True)[e0-1,heat,1]),H+1)
                original=next((d for d in range(1,H+1) if q0<=inverse_bounds(cap,d,True)[e0,heat,0]),H+1)
                if gain < original:
                    if not any(b==0 and m==1 for b,m,*_ in actions(e0,heat,0,cap,0)):
                        raise ArithmeticError("Pre-event migration is inadmissible")
                    prelaunch=1
            start=(step0,e0-prelaunch,heat,prelaunch,q0,training0)
            earliest = None
            for deadline in range(1,H+1):
                policy = deadline_policy(cap,deadline,flexible)
                attainable=policy(*start)[0]
                if attainable != (q0<=inverse_bounds(cap,deadline,flexible)[e0-prelaunch,heat,prelaunch]):
                    raise ArithmeticError("Independent deadline certificate and forward search disagree")
                if attainable:
                    earliest = deadline
                    break
                policy.cache_clear()
            limit=horizon_margin(cap,e0-prelaunch,heat,prelaunch,flexible)
            extras = {}
            if variant=="prepared":
                caps=[horizon_margin(cap+1,e0-prelaunch,heat,prelaunch,True),
                      horizon_margin(cap,min(EMAX,e0+1)-prelaunch,heat,prelaunch,True),
                      horizon_margin(cap,e0-prelaunch,max(0,heat-1),prelaunch,True)]
                extras=dict(capacity_relief=caps[0]-limit,energy_relief=caps[1]-limit,cooling_relief=caps[2]-limit)
            base=dict(state=w.state,variant=variant,failed_port=w.failed_port,guaranteed=earliest is not None,
                      firm_min=5*earliest if earliest else np.nan, debt=q0,max_debt=limit,margin=limit-q0,
                      prelaunch=prelaunch,preparation_kWh=1.5*prelaunch,lead_min=5*prelaunch,**extras)
            if earliest is None:
                # No all-path policy exists, but a causal witness can still clear
                # individual branches. Issue the validated policy with ordinary service fixed.
                fallback=former[former.state==w.state]
                for p in fallback.itertuples():
                    paths.append(dict(state=w.state,variant=variant,path=p.path,clearance_min=p.clearance_min,
                                      end_critical=p.end_debt,end_training=0,training_completed=H*RESERVED,
                                      max_training_pending=0,missed=p.end_debt>0))
                ordered=np.sort(fallback.clearance_min.fillna(np.inf))
                rows.append(dict(base,paths_verified=len(fallback),max_training_pending=0,
                                 p50_min=ordered[len(ordered)//2-1],deadline_misses=int(fallback.end_debt.gt(0).sum())))
                continue
            policy=deadline_policy(cap,earliest,flexible,favor_service=True)
            tested = []
            for shocks in product((0,1),repeat=H):
                _,e,t,p,q,regular = start
                observed = []
                max_regular = 0
                delivered_regular = 0
                for k,s in enumerate(shocks):
                    _,issued = policy(k,e,t,p,q,regular)
                    b,m,n = issued
                    if b+m>e or t+b-int(b==0)>HOTMAX or n>regular+RESERVED:
                        raise ArithmeticError("Borrowed energy, thermal or unreleased service")
                    # Independent forward meter. One previously reserved service unit
                    # is counted once in total capacity and once in the ordinary queue.
                    total = max(0,max(0,cap-t//2)+2*b+2*p-s) + RESERVED
                    incoming = 2+s
                    done = min(q+incoming,total-n)
                    if done<0 or done+n>total:
                        raise ArithmeticError("Exceeded joint service capacity")
                    q += incoming-done
                    regular += RESERVED-n
                    delivered_regular += n
                    max_regular = max(max_regular,regular)
                    e -= b+m
                    t=min(HOTMAX,max(0,t+b-int(b==0))+s)
                    p=m
                    observed.append(q)
                clearance = 5*(1+max((i+1 for i,v in enumerate(observed) if v),default=0)) if w.debt else 0
                missed = q!=0 or regular!=0 or delivered_regular!=H*RESERVED or any(observed[earliest-1:])
                tested.append(dict(state=w.state,variant=variant,path="".join(map(str,shocks)),clearance_min=clearance,
                                   end_critical=q,end_training=regular,training_completed=delivered_regular,
                                   max_training_pending=max_regular,missed=missed))
            paths.extend(tested)
            misses=sum(p["missed"] for p in tested)
            if misses or max(p["clearance_min"] for p in tested)!=5*earliest:
                raise ArithmeticError("Independent deadline replay disagrees")
            ordered=np.sort([p["clearance_min"] for p in tested])
            rows.append(dict(base,paths_verified=len(tested),max_training_pending=max(p["max_training_pending"] for p in tested),
                             p50_min=ordered[len(ordered)//2-1],deadline_misses=misses))
            policy.cache_clear()
    pd.DataFrame(rows).to_csv(OUT/"r3_deadline_dispatch.csv",index=False)
    pd.DataFrame(paths).to_csv(OUT/"r3_deadline_paths.csv",index=False)


if __name__=="__main__":
    test_deadlines()
