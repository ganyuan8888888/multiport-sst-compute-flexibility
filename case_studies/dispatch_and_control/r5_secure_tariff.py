"""Tariff recourse on the fixed day-ahead training plan with device-level thermal guards."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from dispatch import ETA
from inputs import DT
from modal_mission import MultiportSpectrum
from network import background, sweep
from r5_batch_bridge import dc_losses
from r5_routed_dispatch import voltage, standby
from standby_gang_predecessor import SLOTS
from thermal import relative_range


@dataclass
class PhysicalDay:
    bank: np.ndarray
    energy: np.ndarray
    grid: np.ndarray
    temperature: np.ndarray
    decay: np.ndarray
    damage: float
    damage_gradient: np.ndarray
    purchase: float
    bill: float
    release: float
    peak: float
    ramp: float


def wear(temperature):
    # Retain the two sample indices of each counted cycle to differentiate its range and mean.
    gradient=np.zeros_like(temperature)
    total=0.
    for port,device in np.ndindex(temperature.shape[1:]):
        history=np.r_[38.,temperature[:,port,device]]
        unique=np.flatnonzero(np.r_[True,np.diff(history)!=0])
        slope=np.diff(history[unique])
        if len(unique)<2:continue
        turns=unique[np.r_[True,slope[1:]*slope[:-1]<0,True]]
        stack=[];pairs=[]
        for ix in turns:
            stack.append(ix)
            while len(stack)>=3:
                a,b,c=stack[-3:]
                if abs(history[c]-history[b])<abs(history[b]-history[a]):break
                if len(stack)==3:
                    pairs.append((a,b,.5));stack.pop(0)
                else:
                    pairs.append((a,b,1.));stack[-3:]=[c]
        pairs.extend((a,b,.5) for a,b in zip(stack,stack[1:]))
        if not pairs:continue
        a,b,count=np.asarray(pairs).T
        a=a.astype(int);b=b.astype(int)
        delta=history[b]-history[a];mean=(history[b]+history[a])/2
        value=10000.*count*relative_range(abs(delta),mean)
        ranges=np.divide(4.*value,delta,out=np.zeros_like(value),where=delta!=0)
        means=.5*value*(.35/8.617333262e-5)/(mean+273.15)**2
        g=np.zeros_like(history)
        np.add.at(g,a,means-ranges);np.add.at(g,b,means+ranges)
        gradient[:,port,device]=g[1:];total+=value.sum()
    return total,gradient


def damping(load,bank):
    matrix,_=MultiportSpectrum().matrix(1000.*load,1000.*bank,np.zeros(3))
    return -np.linalg.eigvals(matrix).real.max(1)


def physical(load,bank,energy,price,reference,curves):
    net=load-bank
    loss,temp=dc_losses(net,curves)
    grid=net.sum(1)+loss+standby("M4",{})
    damage,gradient=wear(temp)
    purchase=DT*np.dot(grid,price)/1000.
    return PhysicalDay(bank,energy,grid,temp,damping(load,bank),damage,gradient,purchase,
        purchase+.012*DT*abs(bank).sum(),DT*np.maximum(reference-grid,0).sum(),
        np.max(abs(net)),np.quantile(abs(np.diff(grid)),.95))


def derivatives(load,day,curves):
    # The cold plate retains 18.9% of its prior temperature per five minutes.
    # Four separated impulses capture the dominant thermal memory; the acceptance
    # step replays all Foster states and all rainflow cycles without truncation.
    n=len(load);ports=3;lag_count=4;step=.10
    net=load-day.bank;loss0=day.grid-net.sum(1)-standby("M4",{})
    grows=[];gcols=[];gdata=[]
    trows=[];tcols=[];tdata=[]
    alpha=np.empty((n,ports))
    for p in range(ports):
        probe=day.bank.copy();probe[:,p]+=step
        alpha[:,p]=(damping(load,probe)-day.decay)/step
        for colour in range(lag_count):
            source=np.arange(colour,n,lag_count)
            changed=net.copy();changed[source,p]-=step
            loss,temp=dc_losses(changed,curves)
            for lag in range(lag_count):
                start=source[source+lag<n];end=start+lag
                grows.extend(end);gcols.extend(ports*start+p)
                gdata.extend((loss[end]-loss0[end])/step-(lag==0))
                trows.extend((16*end[:,None]+np.arange(16)).ravel())
                tcols.extend(np.repeat(ports*start+p,16))
                tdata.extend(((temp[end]-day.temperature[end])/step).ravel())
    G=sparse.csr_matrix((gdata,(grows,gcols)),shape=(n,ports*n))
    T=sparse.csr_matrix((tdata,(trows,tcols)),shape=(16*n,ports*n))
    A=sparse.csr_matrix((alpha.ravel(),(np.repeat(np.arange(n),ports),np.arange(ports*n))),shape=(n,ports*n))
    return G,T,A


def grid_values(grid,bg,node):
    from r5_routed_dispatch import saturation
    q=voltage(grid,bg,node)
    v=sweep(bg,grid,q,node)[0][:,1:]
    qmax=saturation(grid,np.full(len(grid),1500.),bg,node,1.04)
    # The AFE circle can be reached only if the network also admits that injection.
    test,amps,_=sweep(bg,grid,qmax,node)
    bad=(test[:,1:].min(1)<.95)|(test[:,1:].max(1)>1.05)|(amps.max(1)>300.)
    if bad.any():
        lo=q[bad].copy();hi=qmax[bad].copy()
        for _ in range(27):
            candidate=(lo+hi)/2
            test,amps,_=sweep(bg[bad],grid[bad],candidate,node)
            ok=(test[:,1:].min(1)>=.95)&(test[:,1:].max(1)<=1.05)&(amps.max(1)<=300.)
            lo=np.where(ok,candidate,lo);hi=np.where(ok,hi,candidate)
        qmax[bad]=lo
    return v.min(1),abs(v-1).max(1),qmax


def direction(load,day,base,grid_limits,price,reference,floors,first_free,curves,radius,mode,fixed_sign=False,sensitivity=None):
    n=len(load);m=n*3
    G,T,A=sensitivity if sensitivity is not None else derivatives(load,day,curves)
    eye=sparse.eye(n,format="csr")
    diff=(eye[1:]-eye[:-1]).tocsr()
    jac=[];rhs=[]
    def add(matrix,limit):
        jac.append(sparse.csr_matrix(matrix))
        rhs.append(np.atleast_1d(limit))
    grid0,grid_slope=grid_limits
    for idx,sign in ((0,-1.),(1,1.)):
        bound=sign*grid0[idx]
        best=bound.max()
        # Constraint on the worst bus/time, linearized in actual metered import.
        add(sparse.diags(sign*grid_slope[idx])@G,best-bound+sign*grid_slope[idx]*(base.grid-day.grid))
    peak_q=int(np.argmax(grid0[2]))
    add(G[peak_q],base.grid[peak_q]-day.grid[peak_q])
    target_margin=np.full(n,base.decay.min())
    movable=np.arange(n)>=first_free
    movable[168]=False
    # Leave a small inward modeling allowance when choosing a step at the worst free point.
    target_margin[movable]+=base.decay.min()*1.e-5
    if mode=="restore":
        target_margin[movable]+=max(0.,base.decay.min()-day.decay.min())
    add(-A,day.decay-target_margin+1.e-8)
    fault_slots=np.unique(np.r_[np.asarray(SLOTS)-1,SLOTS])
    add(G[fault_slots],base.grid[fault_slots]-day.grid[fault_slots])
    upper=base.temperature.max()-day.temperature.ravel()
    if mode=="restore":
        upper-=np.maximum(0.,-upper)
    critical=upper<1.
    add(T[critical],upper[critical]+1.e-9)
    wear_slack=base.damage-day.damage
    if mode=="restore":
        wear_slack-=max(0.,-wear_slack)
    add(day.damage_gradient.ravel()@T,wear_slack+1.e-8)
    # The called intervals and tariff change times are available at dispatch.
    # Their signed delivery lower-bounds the actual positive-part daily service.
    call=day.grid<reference
    add(DT*G[call].sum(axis=0),day.release-base.release)
    old_steps=np.abs(np.diff(base.grid))
    prior_misses=int(np.sum(old_steps[:first_free-1]>base.ramp+1.e-8))
    slots=np.arange(first_free-1,n-1)
    exceptions=list(slots[old_steps[slots]>1.])
    changes=[i for i in slots if price[i]!=price[i+1] and i not in exceptions]
    changes.sort(key=lambda i:-abs(price[i+1]-price[i]))
    exceptions+=changes[:max(0,14-prior_misses-len(exceptions))]
    ordinary=np.setdiff1d(slots,exceptions)
    ramp_guard=min(.012,base.ramp)
    dg=(diff@G)[ordinary]
    dp=np.diff(day.grid)[ordinary]
    for sign in (1.,-1.):
        add(sign*dg,ramp_guard-sign*dp)
        add(sign*(diff@G)[slots],old_steps.max()-sign*np.diff(day.grid)[slots])
    bank=day.bank
    charging=np.maximum(-bank,0.)
    discharging=np.maximum(bank,0.)
    lo=np.maximum.reduce((np.full_like(bank,-radius),-100.-bank,load-bank-base.peak))
    hi=np.minimum.reduce((np.full_like(bank,radius),100.-bank,load-bank+base.peak))
    lo[:first_free]=0.;hi[:first_free]=0.
    # Reserve the pre-fault energy and upper import using the physical conditions above and
    # below. Lock only the operating point of the independent fast-control replay.
    lo[168]=0.;hi[168]=0.
    lo=np.minimum(lo,0.);hi=np.maximum(hi,0.)
    unit=sparse.eye(m,format="csr")
    E=sparse.kron(eye-sparse.diags(np.ones(n-1),-1,shape=(n,n)),sparse.eye(3),format="csr")
    # x is additional terminal discharge, dc the change in charging power.
    # Their sum is the change in discharging power. Storage efficiency applies to each direction.
    model_eq=sparse.hstack((DT/ETA*unit,E,DT*(1./ETA-ETA)*unit),format="csr")
    lower=43.5-day.energy;higher=178.-day.energy
    lower[-1]=higher[-1]=0.
    for t in SLOTS:
        lower[t-1:t+1]=np.maximum(lower[t-1:t+1],0.)
    wallet=DT*np.asarray(price@G).ravel()/1000.
    bill=wallet+.012*DT
    add(wallet,base.purchase-day.purchase)
    ebounds=[];erhs=[]
    for failed in range(3):
        keep=np.ones(3);keep[failed]=0
        healthy=sparse.kron(eye,keep[None,:],format="csr")
        ebounds.extend([-healthy,-healthy[:-1]])
        stored=day.energy@keep
        erhs.extend([stored-floors[:,failed],stored[:-1]-floors[1:,failed]])
    service_gradient=np.asarray(DT*G[call].sum(axis=0)).ravel()
    if mode=="service":
        objective=service_gradient+.001*bill
    elif mode=="restore":
        # Minimize estimated physical cycling on a partially retained tariff and service gain.
        objective=np.asarray(day.damage_gradient.ravel()@T).ravel()+.1*bill
    else:
        objective=bill+.005*service_gradient
    base_ub=sparse.block_diag((sparse.vstack(jac),sparse.vstack(ebounds)),format="csr")
    zero=sparse.csr_matrix((m,m))
    discharge_row=sparse.hstack((unit,zero,unit),format="csr")
    fee=np.r_[bill,np.zeros(m),np.full(m,2*.012*DT)]
    model_ub=sparse.vstack((sparse.hstack((base_ub,sparse.csr_matrix((base_ub.shape[0],m)))),
                             discharge_row,-discharge_row,sparse.csr_matrix(fee)),format="csr")
    retained=.5 if mode=="restore" else 0.
    retained_cost=base.bill-retained*max(0.,base.bill-day.bill)
    upper_rhs=np.r_[np.concatenate(rhs+erhs),(100.-discharging).ravel(),discharging.ravel(),retained_cost-day.bill]
    if retained:
        service_row=sparse.hstack((sparse.csr_matrix(service_gradient[None,:]),sparse.csr_matrix((1,2*m))))
        model_ub=sparse.vstack((model_ub,service_row),format="csr")
        upper_rhs=np.r_[upper_rhs,(1.-retained)*(day.release-base.release)]
    charge_lo=-charging.copy();charge_hi=100.-charging
    frozen=(lo==0)&(hi==0)
    charge_lo[frozen]=charge_hi[frozen]=0.
    bounds=np.column_stack((np.r_[lo.ravel(),lower.ravel(),charge_lo.ravel()],
                            np.r_[hi.ravel(),higher.ravel(),charge_hi.ravel()]))
    charge_fee=2*.012*DT*({"service":.001,"restore":.1}.get(mode,1.))
    c=np.r_[objective,np.zeros(m),np.full(m,charge_fee)]
    if fixed_sign:
        nonnegative=np.where(abs(bank)>1.e-7,bank>=0,price[:,None]>=np.median(price)).ravel()
        flat=np.flatnonzero(nonnegative)
        bounds[2*m+flat,0]=bounds[2*m+flat,1]=-charging.ravel()[flat]
        flat=np.flatnonzero(~nonnegative)
        model_ub=sparse.vstack((model_ub,discharge_row[flat]),format="csr")
        upper_rhs=np.r_[upper_rhs,-discharging.ravel()[flat]]
    for _ in range(4):
        sol=linprog(c,A_ub=model_ub,b_ub=upper_rhs,A_eq=model_eq,b_eq=np.zeros(m),bounds=bounds,
                    method="highs",options={"threads":1})
        if not sol.success:return None,sol.message
        x=sol.x[:m].reshape(n,3)
        charge=charging+sol.x[2*m:].reshape(n,3)
        dis=bank+x+charge
        overlap=np.flatnonzero(np.minimum(charge,dis).ravel()>2.e-7)
        if not len(overlap):
            return (x,sol.x[m:2*m].reshape(n,3)),""
        # Re-solve contested intervals with one physical direction. The optimization
        # never credits simultaneous charging and discharging as delivered reserve.
        discharge_first=(dis-charge).ravel()[overlap]>=0.
        pos=overlap[discharge_first]
        bounds[2*m+pos,0]=bounds[2*m+pos,1]=-charging.ravel()[pos]
        neg=overlap[~discharge_first]
        if len(neg):
            model_ub=sparse.vstack((model_ub,discharge_row[neg]),format="csr")
            upper_rhs=np.r_[upper_rhs,-discharging.ravel()[neg]]
    return None,"Could not isolate physically exclusive bank directions"


def refine(load,bank,energy,ctx,reference,floors,first_free,curves,node,mode,steps=2,trace=None):
    price=ctx["price"];bg=background()
    base=physical(load,bank,energy,price,reference,curves)
    grid0=grid_values(base.grid,bg,node)
    near=grid_values(base.grid+1.,bg,node)
    slope=[b-a for a,b in zip(grid0,near)]
    if mode=="reconcile":
        return reconcile(load,base,grid0,slope,price,reference,floors,first_free,curves,node,bg,trace)
    day=base
    sensitivity=None
    for k in range(2*steps):
        if sensitivity is None:sensitivity=derivatives(load,day,curves)
        fixed_sign=k%2==1
        result,reason=direction(load,day,base,(grid0,slope),price,reference,floors,first_free,curves,
                                20./(1+k//2),mode,fixed_sign,sensitivity)
        if result is None:
            if trace is not None:trace.append(dict(iteration=k+1,step=0,accepted=False,reason=reason))
            continue
        x,de=result
        trial=None
        for power in range(6):
            fraction=.5**power
            final=day.bank+x
            withdrawal0=np.where(day.bank>=0,day.bank/ETA,day.bank*ETA)
            withdrawal1=np.where(final>=0,final/ETA,final*ETA)
            withdrawal=withdrawal0+fraction*(withdrawal1-withdrawal0)
            b=np.where(withdrawal>=0,withdrawal*ETA,withdrawal/ETA)
            e=day.energy+fraction*de
            check=100.-np.cumsum(np.where(b>=0,b/ETA,b*ETA)*DT,axis=0)
            if np.max(abs(check-e))>2.e-6 or np.max(abs(e[-1]-100.))>1.e-6:
                raise ArithmeticError("Tariff recourse lost its exact cyclic energy state")
            candidate=physical(load,b,e,price,reference,curves)
            gains=dict(cost=base.bill-candidate.bill,purchase=base.purchase-candidate.purchase,
                       release=candidate.release-base.release,damage=base.damage-candidate.damage,
                       temp=base.temperature.max()-candidate.temperature.max(),
                       decay=candidate.decay.min()-base.decay.min(),current=base.peak-candidate.peak,
                       ramp=base.ramp-candidate.ramp)
            eligible=(min(gains.values())>=-1.e-7 and candidate.bill<day.bill-1.e-6)
            if eligible:
                low,worst,qcap=grid_values(candidate.grid,bg,node)
                eligible=low.min()>=grid0[0].min()-1.e-10 and worst.max()<=grid0[1].max()+1.e-10 and qcap.max()>=grid0[2].max()-1.e-6
                gains.update(min_voltage=low.min()-grid0[0].min(),max_deviation=grid0[1].max()-worst.max(),qcap=qcap.max()-grid0[2].max())
            if trace is not None:trace.append(dict(iteration=k+1,step=fraction,accepted=bool(eligible),**gains))
            if eligible:
                trial=candidate;break
        if trial is not None:
            day=trial
            sensitivity=None
    return day.bank,day.energy


def reconcile(load,base,grid0,slope,price,reference,floors,first_free,curves,node,bg,trace):
    # Internal SQP trials can be outside the incumbent performance envelope. Only
    # independently replayed points satisfying every original guard can be issued.
    iterate=base;issued=base
    for k,radius in enumerate((24.,12.,6.,3.,1.5)):
        mode="service" if k==0 else "restore"
        deriv=derivatives(load,iterate,curves)
        result,reason=direction(load,iterate,base,(grid0,slope),price,reference,floors,first_free,
                                curves,radius,mode,fixed_sign=k>0,sensitivity=deriv)
        if result is None and k>0:
            result,reason=direction(load,iterate,base,(grid0,slope),price,reference,floors,first_free,
                                    curves,radius,mode,sensitivity=deriv)
        if result is None:
            if trace is not None:trace.append(dict(iteration=k+1,accepted=False,reason=reason))
            break
        x,de=result
        b=iterate.bank+x;e=iterate.energy+de
        actual=100.-np.cumsum(np.where(b>=0,b/ETA,b*ETA)*DT,axis=0)
        if np.max(abs(actual-e))>2.e-6:
            raise ArithmeticError("Inconsistent storage withdrawal in tariff repair")
        candidate=physical(load,b,e,price,reference,curves)
        low,worst,qcap=grid_values(candidate.grid,bg,node)
        gains=dict(cost=base.bill-candidate.bill,purchase=base.purchase-candidate.purchase,
                   release=candidate.release-base.release,damage=base.damage-candidate.damage,
                   temp=base.temperature.max()-candidate.temperature.max(),decay=candidate.decay.min()-base.decay.min(),
                   current=base.peak-candidate.peak,ramp=base.ramp-candidate.ramp,
                   min_voltage=low.min()-grid0[0].min(),max_deviation=grid0[1].max()-worst.max(),
                   qcap=qcap.max()-grid0[2].max())
        eligible=(all(v>=-1.e-8 for key,v in gains.items() if key not in ("min_voltage","max_deviation"))
                  and min(gains["min_voltage"],gains["max_deviation"])>=-1.e-10 and candidate.bill<issued.bill-1.e-6)
        if trace is not None:trace.append(dict(iteration=k+1,step=1.,accepted=bool(eligible),**gains))
        if eligible:
            issued=candidate
            break
        iterate=candidate
    return issued.bank,issued.energy
