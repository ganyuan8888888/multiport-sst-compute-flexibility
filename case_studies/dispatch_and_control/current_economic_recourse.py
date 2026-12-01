"""Cash and per-port current optimization with the actual 5-minute workload and N-1 recovery game.

The first reallocation holds the signed site storage totals fixed at every time.
Further candidates can move the import trajectory while respecting the incumbent's
daily total-variation budget. Controllers never read the three comparator schedules.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from certified_job_dispatch import DesignMatrix
from dispatch import ETA
from electrical import CELLS, R_WIND, VDC, electrical_input, BusModel
from feeder_voltage_experiment import saturation, voltage_feedback
from inputs import DT, OUT
from network import background, sweep
from preventive_voltage_response import derive_floors, verify_endpoints
from thermal import mission
from voltage_limit_study import secure_import_limits


def storage_plan(load, price, old, loss, current_limit, objective, survivor, cash_limit=None,
                 keep_totals=False, ramp_contract=True, weak_limit=None, weak_slots=None, min_bank_kWh=43., thermal_weights=None,
                 max_grid_step=None, ordinary_grid_step=None, release_contract=None, step_windows=None,
                 selectable_steps=None, search_seconds=75., committed_battery=None, variation_budget=None, terminal_floor_kW=None, purchase_weight=1., grid_envelope=None, thermal_share=None, continuous_solver=None):
    n=len(load)
    ids=np.arange(9*n).reshape(3,n,3)
    charge, discharge, energy=ids
    p=9*n+np.arange(n)
    ramp=10*n+np.arange(n-1)
    peak=11*n-1
    movement=np.arange(peak+1,peak+1+(3*(n-1) if thermal_weights is not None else 0))
    size=peak+1+len(movement)
    if thermal_share is not None:
        ratios,weight=thermal_share
        if (np.shape(ratios)!=(3,) or np.any(ratios<0) or abs(np.sum(ratios)-1.)>1e-9 or weight<=0):
            raise ValueError("Invalid terminal power shares")
        sharing=np.arange(size,size+3*n).reshape(n,3);size+=3*n
    if selectable_steps is not None:
        if ordinary_grid_step is None or max_grid_step is None or not ramp_contract or keep_totals or step_windows is not None:
            raise ValueError("Flexible step timing needs ordinary and maximum ramp limits")
        selectable_steps=np.unique(np.asarray(selectable_steps,dtype=int))
        if np.any((selectable_steps<0)|(selectable_steps>=n-1)):
            raise ValueError("Flexible step outside the day")
    flags=size+np.arange(0 if selectable_steps is None else len(selectable_steps));size+=len(flags)
    if thermal_weights is not None:
        movement=movement.reshape(n-1,3)
        if thermal_weights.shape!=(n-1,3) or np.min(thermal_weights)<=0:raise ValueError("Invalid bank thermal weights")
    lo=np.zeros(size);hi=np.full(size,np.inf)
    hi[charge]=100.;hi[discharge]=100.
    if committed_battery is not None:
        past=np.asarray(committed_battery,float)
        if past.ndim!=2 or past.shape[1]!=3 or len(past)>n or not np.isfinite(past).all() or np.max(np.abs(past),initial=0.)>100.+1e-7:
            raise ValueError("Invalid already-issued battery trajectory")
        for ix,amount in ((charge,np.maximum(-past,0)),(discharge,np.maximum(past,0))):
            lo[ix[:len(past)]]=hi[ix[:len(past)]]=amount
    lo[energy]=min_bank_kWh;hi[energy]=178.;lo[energy[-1]]=hi[energy[-1]]=100.
    lo[p]=-1000.;hi[p]=1500.
    if grid_envelope is not None:
        future=p[len(past):] if committed_battery is not None else p
        lower_import,upper_import=grid_envelope
        future_t=range(n-len(future),n)
        lo[future]=np.maximum(lo[future],np.broadcast_to(lower_import,(n,))[future_t])
        hi[future]=np.minimum(hi[future],np.broadcast_to(upper_import,(n,))[future_t])
        if np.any(lo[future]>hi[future]):raise ValueError("Empty operating-point envelope")
    hi[flags]=1.
    hi[peak]=current_limit
    cost=np.zeros(size)
    cost[p]=price*DT/1000.
    cost[charge]=cost[discharge]=.012*DT
    rows=DesignMatrix()
    for t in range(n):
        c=charge[t];d=discharge[t];e=energy[t]
        rows.constrain([(p[t],1.),*zip(c,[-1.]*3),*zip(d,[1.]*3)],
                       load[t].sum()+loss[t],load[t].sum()+loss[t],"metered import")
        for j in range(3):
            initial=[(energy[t-1,j],-1.)] if t else []
            target=0. if t else 100.
            rows.constrain([(e[j],1.),(c[j],-DT*ETA),(d[j],DT/ETA),*initial],
                           target,target,"bank energy")
            rows.constrain([(c[j],1.),(d[j],-1.),(peak,-1.)],-np.inf,-load[t,j],"positive terminal current")
            rows.constrain([(d[j],1.),(c[j],-1.),(peak,-1.)],-np.inf,load[t,j],"negative terminal current")
            if terminal_floor_kW is not None and (committed_battery is None or t>=len(past)):
                rows.constrain([(c[j],1.),(d[j],-1.)],terminal_floor_kW[j]-load[t,j],np.inf,"low-load commutation guard")
            if thermal_share is not None:
                offset=load[t,j]+ratios[j]*loss[t]
                for sign in (-1.,1.):
                    rows.constrain([(c[j],sign),(d[j],-sign),(p[t],-sign*ratios[j]),(sharing[t,j],-1.)],
                                   -np.inf,-sign*offset,"distance from thermally balanced port sharing")
            healthy=[k for k in range(3) if k!=j]
            required=survivor[t,j]
            rows.constrain([(e[k],1.) for k in healthy],required,np.inf,"surviving energy at endpoint")
            if t:
                rows.constrain([(energy[t-1,k],1.) for k in healthy],required,np.inf,"surviving energy at entry")
            elif required>200.+1e-8:
                raise ValueError("Initial energy insufficient for this recovery commitment")
        if thermal_weights is not None and t:
            for j in range(3):
                change=load[t,j]-load[t-1,j]
                for sign in (-1.,1.):
                    rows.constrain([(c[j],sign),(d[j],-sign),(charge[t-1,j],-sign),
                            (discharge[t-1,j],sign),(movement[t-1,j],-1.)],-np.inf,-sign*change,"terminal fluctuation")
        if keep_totals:
            b=old["battery"][t]
            dis=np.maximum(b,0.).sum();ch=np.maximum(-b,0.).sum()
            rows.constrain(zip(c,[1.]*3),ch,ch,"issued aggregate charge")
            rows.constrain(zip(d,[1.]*3),dis,dis,"issued aggregate discharge")
        if t:
            for s in (-1.,1.):
                rows.constrain([(p[t],s),(p[t-1],-s),(ramp[t-1],-1.)],-np.inf,0.,"absolute grid ramp")
    if not keep_totals:
        old_steps=np.abs(np.diff(old["pg"]))
        if variation_budget is None:
            variation_budget=old_steps.sum()
        if np.isfinite(variation_budget):
            rows.constrain(zip(ramp,np.ones(n-1)),-np.inf,variation_budget,"daily import variation budget")
        if ramp_contract:
            # Retain the original high-ramp windows and tighten only the ordinary ramp contract.
            exceptions=(np.argsort(-old_steps,kind="stable")[:int(.05*(n-1))] if step_windows is None else np.asarray(step_windows,dtype=int))
            if len(np.unique(exceptions))>int(.05*(n-1)) or np.any((exceptions<0)|(exceptions>=n-1)):
                raise ValueError("Too many exceptional ramp intervals or bad step index")
            mask=np.ones(n-1,dtype=bool);mask[exceptions]=False
            if ordinary_grid_step is None:
                hi[ramp[mask]]=np.percentile(old_steps,95)
            else:
                hi[ramp[mask]]=ordinary_grid_step
        if selectable_steps is not None:
            hi[ramp]=ordinary_grid_step
            hi[ramp[selectable_steps]]=max_grid_step
            for pos,flag in zip(selectable_steps,flags):
                rows.constrain([(ramp[pos],1.),(flag,ordinary_grid_step-max_grid_step)],-np.inf,ordinary_grid_step,"dispatchable ramp time")
            rows.constrain(zip(flags,np.ones(len(flags))),-np.inf,int(.05*(n-1)),"daily exceptional steps")
        if max_grid_step is not None:
            hi[ramp]=np.minimum(hi[ramp],max_grid_step)
    if committed_battery is not None and len(past)>1:
        # Realized imports from an earlier issue can exceed a new forecast's
        # ramp allowance. The past is fixed; the new allowance starts now.
        committed_import=(load[:len(past)]-past).sum(1)+loss[:len(past)]
        k=ramp[:len(past)-1]
        hi[k]=np.maximum(hi[k],abs(np.diff(committed_import))+1.e-8)
    if weak_slots is not None:
        for t in np.flatnonzero(weak_slots):
            rows.constrain([(p[t],1.)],-np.inf,weak_limit[t],"contingency import cap")
    if release_contract is not None:
        reference, called, required_kwh = release_contract
        called=np.asarray(called,dtype=bool)
        if called.shape!=(n,) or np.shape(reference)!=(n,) or required_kwh<0:
            raise ValueError("Invalid delivered flexibility contract")
        # On a frozen set of delivery windows the signed reduction is a lower
        # bound on the day-ahead meter's total positive reduction.
        rows.constrain(zip(p[called],np.full(called.sum(),DT)),-np.inf,
                       DT*np.sum(reference[called])-required_kwh,"firm metered import reduction")
    if cash_limit is not None:
        k=np.flatnonzero(cost)
        rows.constrain(zip(k,cost[k]),-np.inf,cash_limit,"operating cost envelope")
    A,lb,ub=rows.finalize(size)
    from scipy.sparse import vstack
    eq=(lb==ub);upper=(~eq)&np.isfinite(ub);lower=(~eq)&np.isfinite(lb)
    Aub=vstack((A[upper],-A[lower]),format="csr")
    bub=np.r_[ub[upper],-lb[lower]]
    merit=cost.copy()
    merit[p]*=purchase_weight
    if objective=="release":
        if release_contract is None:
            raise ValueError("Specify delivery windows before optimizing active flexibility")
        merit=1e-8*cost
        merit[p[np.asarray(release_contract[1],dtype=bool)]]+=DT
    if objective=="current":
        merit[:]=0.;merit[peak]=1.
        # Resolves equal peak faces in favor of lower throughput and smaller import variation.
        merit+=1.e-6*cost;merit[ramp]+=1.e-8
    if thermal_weights is not None:
        merit=1.e-6*cost
        merit[movement]=thermal_weights
    if thermal_share is not None:merit[sharing]=weight
    rhs={"A_ub":Aub,"b_ub":bub,"A_eq":A[eq],"b_eq":lb[eq],"bounds":list(zip(lo,hi))}
    if len(flags):
        from scipy.optimize import milp,Bounds,LinearConstraint
        integral=np.zeros(size);integral[flags]=1
        answer=milp(merit,integrality=integral,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lb,ub),
                    options={"threads":1,"time_limit":search_seconds,"mip_rel_gap":1e-5})
        if answer.x is None:return None,answer.message
    else:
        answer=(linprog(merit,**rhs,method="highs",options={"threads":1}) if continuous_solver is None
                else continuous_solver(merit,A,lb,ub,lo,hi))
        if not answer.success:return None,answer.message
    out=answer.x
    if out[energy].min()<min_bank_kWh-1e-6:
        raise ArithmeticError("Lower bank energy bound")
    dual=np.minimum(out[charge],out[discharge])
    if dual.max()>1e-6:
        # Exact port-wise exclusion. Add binaries only at ambiguous operating points;
        # the optimum remains globally feasible once no physical overlap is left.
        from scipy.optimize import milp,Bounds,LinearConstraint
        from scipy.sparse import hstack,coo_matrix
        ambiguous=set()
        while dual.max()>1e-6:
            ambiguous.update(map(tuple,np.argwhere(dual>1e-6)))
            order=sorted(ambiguous);m=len(order);rr=[];cc=[];vv=[]
            for k,(t,j) in enumerate(order):
                rr.extend((2*k,2*k,2*k+1,2*k+1))
                cc.extend((charge[t,j],size+k,discharge[t,j],size+k));vv.extend((1.,-100.,1.,100.))
            extra=coo_matrix((vv,(rr,cc)),shape=(2*m,size+m)).tocsr()
            full=vstack((hstack((A,coo_matrix((A.shape[0],m)))),extra),format="csr")
            integral=np.zeros(size);integral[flags]=1
            sol=milp(np.r_[merit,np.zeros(m)],integrality=np.r_[integral,np.ones(m)],
                     bounds=Bounds(np.r_[lo,np.zeros(m)],np.r_[hi,np.ones(m)]),
                     constraints=LinearConstraint(full,np.r_[lb,np.full(2*m,-np.inf)],np.r_[ub,np.tile([0.,100.],m)]),
                     options={"time_limit":75.,"mip_rel_gap":1e-7,"threads":1})
            if sol.x is None:return None,sol.message
            out=sol.x[:size]
            dual=np.minimum(out[charge],out[discharge])
    if len(flags) and (np.max(abs(out[flags]-np.round(out[flags])))>1e-6 or np.sum(out[flags]>.5)>int(.05*(n-1))):
        raise ArithmeticError("Fractional ramp-window decision")
    bat=out[discharge]-out[charge]
    en=out[energy]
    derived=100.+np.cumsum(np.where(bat>=0.,-bat/ETA,-bat*ETA)*DT,axis=0)
    if (np.max(abs(derived-en))>2e-6 or abs(en[-1]-100.).max()>1e-6 or
            en.min()<min_bank_kWh-1e-6 or en.max()>178.+1e-6 or abs(bat).max()>100.+1e-6):
        raise ArithmeticError("Signed bank dispatch fails physical replay")
    return (bat,en,float(cost@out),out[p]),"ok"


def physical(day,bat,en,price,bg,verified=False,floors=None,arrivals=None):
    load=day["load"];net=load-bat;node=int(day["node"])
    rms=np.array([electrical_input(v*1000.)[1] for v in net])
    tj,chip,damage,_,_=mission(rms)
    loss=CELLS*(4*chip+R_WIND*rms**2).sum(1)/1000.;p=net.sum(1)+loss
    vmin=[];vmax=[];bad=[];charges=[]
    for source in (1.04,1.02):
        q=(saturation(p,day["q"],bg,node,source) if source==1.04 else voltage_feedback(p,day["q"],bg,node,source))
        v,iline,_=sweep(bg,p,q,node,vsub=source)
        guard=np.hypot(p,q)-1250.*v[:,node-1]
        if guard.max()>.002 or iline.max()>300.:
            raise ArithmeticError("Delivered AC command outside converter or feeder current capability")
        s=v[:,1:]
        vmin.append(s.min());vmax.append(abs(s-1.).max())
        bad.append(5*int((np.maximum(.95-s.min(1),0.)+np.maximum(s.max(1)-1.05,0.)>1.e-7).sum()))
        charges.append(q.copy())
    # The standing standby account is evaluated separately when comparing cash totals.
    cost=np.dot(p,price)*DT/1000.+.012*abs(bat).sum()*DT+day["fees"][1:3].sum()+.25*damage.sum()
    metrics=dict(cost_excluding_standby_USD=cost,procurement_USD=np.dot(p,price)*DT/1000.,
                 battery_throughput_kWh=abs(bat).sum()*DT,peak_dc_A=abs(net).max()*1000/VDC,
                 peak_winding_A=rms.max(),thermal_proxy_max_C=tj.max(),five_min_ramp_P95_kW=np.percentile(abs(np.diff(p)),95),
                 grid_variation_kW=abs(np.diff(p)).sum(),nominal_min_pu=vmin[0],nominal_max_dev_pct=100*vmax[0],
                 nominal_violation_min=bad[0],weak_violation_min=bad[1],gross_min_bank_kWh=en.min())
    proof=None
    if verified:
        proof=verify_endpoints(day,arrivals,bat,en,floors)
        metrics.update(guaranteed_min_decay_s=proof.decay_bound_s.min(),guaranteed_peak_C=proof.peak_junction_bound_C.max(),
                       minimum_inverse_margin=proof.recovery_slack.min(),winding_slack_A=proof.winding_headroom_A.min(),
                       phase_slack_rad=proof.phase_headroom_rad.min())
    return metrics,loss,charges,p,proof


def run_bank_screen():
    old=dict(np.load(OUT/"day_M4ramp14.npz"));data=np.load(OUT/"day_input.npz")
    price=data["price"];arr=data["inference"];bg=background()
    floor,heat=derive_floors(old,arr)
    baseline,initial,_,_,_=physical(old,old["battery"],old["energy"],price,bg)
    print("Issued plan",baseline,flush=True)
    records=[dict(experiment="issued",iteration=0,status="replayed",**baseline)]
    settings=[("same_totals","current",True,False,450.),("economic","cash",False,True,450.),
              ("economic_current","cash",False,True,180.),("relaxed_ramp","cash",False,False,180.)]
    for label,objective,keep,contract,cap in settings:
        loss=initial.copy()
        for k in range(2):
            answer,msg=storage_plan(old["load"],price,old,loss,cap,objective,floor,
                                    keep_totals=keep,ramp_contract=contract)
            if answer is None:
                records.append(dict(experiment=label,iteration=k,status=msg))
                print(label,msg,flush=True);break
            bat,en,proxy,_=answer
            metrics,physical_loss,qs,pg,_=physical(old,bat,en,price,bg)
            records.append(dict(experiment=label,iteration=k+1,status="replayed",cash_proxy_USD=proxy,**metrics))
            np.savez_compressed(OUT/("bank_screen_"+label+".npz"),battery=bat,energy=en,q=qs[0],weak_q=qs[1],pg=pg)
            loss=physical_loss
            print(label,k+1,round(metrics["cost_excluding_standby_USD"],3),round(metrics["peak_dc_A"],2),
                  metrics["weak_violation_min"],round(metrics["five_min_ramp_P95_kW"],4),flush=True)
            if keep:break
        pd.DataFrame(records).to_csv(OUT/"bank_allocation_trials.csv",index=False)


def verify_reallocation():
    """Verify the fixed site trajectory branch in its own files, with all issued jobs intact."""
    from shutil import copyfile
    from dispatch import replay_day
    from commutation_losses import one_day
    from mission_domain_trials import fault_missions
    from electrical import terminal
    tag="M4bankBalanced"
    old=dict(np.load(OUT/"day_M4ramp14.npz"))
    data=np.load(OUT/"day_input.npz")
    new=np.load(OUT/"bank_screen_same_totals.npz")
    bat=new["battery"];en=new["energy"]
    for signed in (1,-1):
        if not np.allclose(np.maximum(signed*bat,0).sum(1),np.maximum(signed*old["battery"],0).sum(1),atol=1.e-7,rtol=0):
            raise ArithmeticError("Executed site charging or discharging changed")
    copyfile(OUT/"assign_M4ramp14.npz",OUT/("assign_"+tag+".npz"))
    plan=np.load(OUT/("assign_"+tag+".npz"))["plan"]
    day=replay_day("M4",plan,(bat,en),new["q"],OUT/("day_"+tag+".npz"))
    for name in ("load","seats","saved","pending"):
        if not np.array_equal(old[name],day[name]):
            raise ArithmeticError("Altered service commitment: "+name)
    _,hot=derive_floors(old,data["inference"])
    proof=verify_endpoints(day,data["inference"],bat,en,hot)
    proof.to_csv(OUT/"bank_balanced_certificates.csv",index=False)
    checks=(proof.decay_bound_s.min()>=6 and proof.peak_junction_bound_C.max()<=88 and
            proof.winding_headroom_A.min()>=-1.e-8 and proof.phase_headroom_rad.min()>=0 and proof.recovery_slack.min()>=0)
    print("End-point recovery and electrothermal constraints:",bool(checks),flush=True)
    one_day(tag)
    faults=fault_missions((tag,),"bank_balanced_fault_missions.csv",policy="M4")
    faults.to_csv(OUT/"bank_balanced_fault_cases.csv",index=False)
    if len(faults)!=18 or faults.duplicated(["fault_slot","failed_port"]).any():
        raise ArithmeticError("Incomplete fault population")
    scores=[]
    for name in ("M1","M2","M3","M4ramp14",tag):
        stored=dict(np.load(OUT/("day_"+name+".npz")))
        profile=stored["pg"]
        q=saturation(profile,stored["q"],background(),int(stored["node"]),1.04)
        voltage=sweep(background(),profile,q,int(stored["node"]),vsub=1.04)[0]
        primary=np.hypot(profile,q)/(np.sqrt(3)*12.66*voltage[:,int(stored["node"])-1])
        secondary=np.stack([abs(CELLS*terminal(p)[1:])/VDC for p in stored["phase"]])
        if not np.allclose(secondary,abs(stored["load"]-stored["battery"])*1000/VDC,atol=1.e-5):
            raise ArithmeticError("Internal terminal power does not reproduce bank net demand")
        chip=np.load(OUT/("device_mission_"+name+".npz"))
        scores.append(dict(policy=name,peak_ac_A=primary.max(),peak_dc_A=secondary.max(),maximum_port_A=max(primary.max(),secondary.max()),
                           peak_junction_C=chip["Tj"].max(),damage_index=chip["damage_index"].sum(),
                           minimum_decay_s=stored["alpha"].min(),total_fees_excluding_standby_USD=stored["fees"].sum(),
                           P95_grid_ramp_kW=np.percentile(abs(np.diff(profile)),95)))
    pd.DataFrame(scores).to_csv(OUT/"bank_balanced_outcomes.csv",index=False)
    print("Fully restored",int(faults.all_restored.sum()),"/18; minimum recovery slack",proof.recovery_slack.min(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-reallocation",action="store_true")
    options=parser.parse_args()
    with threadpool_limits(1):
        if options.verify_reallocation:
            verify_reallocation()
        else:
            run_bank_screen()
