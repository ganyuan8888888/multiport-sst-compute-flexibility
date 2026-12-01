"""M4-only healthy-bank redispatch after isolation and native-policy outage replay."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from threadpoolctl import threadpool_limits
from inputs import OUT, DT
from dispatch import ETA
from certified_job_dispatch import DesignMatrix
from checkpoints import normal
from m4_checkpoint_policy import reservations, issued_reservations
from rack_transfer import rack_loads, decide_fault
from task_recovery import PortRecovery
from requalified_normal import CASES
from m4_dispatch_refinement import POLICY
from mission_domain_trials import fault_missions
from case_recovery_sections import OpenPortDynamics
from region_certificate import history
from standby_gang_predecessor import SLOTS


def masks_from(table, slot="slot"):
    cols=["mask_A","mask_B","mask_C"]
    if any(g[cols].drop_duplicates().shape[0]!=1 for _,g in table.groupby(slot)):
        raise ArithmeticError("A prefault action depends on the realized failed port")
    return {s:tuple(map(int,g[cols].iloc[0])) for s,g in table.groupby(slot)}


def balance_after_trip(day,rack_kw,failed,slot,route,ride):
    # The fault is already observed. The first dispatch interval follows the
    # issued action. Forecasts use the attached racks and the issued job slots.
    ids=np.flatnonzero(np.arange(3)!=failed)
    horizon=6
    interval=slice(slot,slot+horizon)
    gross=day["load"][interval].copy()
    for rack,dest in enumerate(route):
        if dest>=0 and ride[rack].eligible:
            gross[:,dest]+=rack_kw[interval,failed,rack]
    gross=gross[:,ids]
    old=day["battery"][interval][:,ids]
    ch0=np.maximum(-old,0.); dis0=np.maximum(old,0.)
    n=horizon*2
    charge,discharge,energy,mode=np.arange(4*n).reshape(4,horizon,2)
    peak=4*n; imbalance=peak+1+np.arange(horizon); decay=peak+1+horizon; size=decay+1
    lo=np.zeros(size); hi=np.full(size,np.inf)
    bank_floor=float(day.get('recovery_energy_floor',43.))
    hi[charge]=hi[discharge]=100.;lo[energy]=bank_floor;hi[energy]=178.
    hi[mode]=1.
    # Preserve each bank's signed energy budget during loss of one port.
    hi[charge[old>1e-7]]=0.;hi[discharge[old< -1e-7]]=0.
    start=day["energy"][slot-1,ids]
    price=np.load(OUT/"day_input.npz")["price"][interval]
    rows=DesignMatrix()
    for j in range(2):
        lo[charge[0,j]]=hi[charge[0,j]]=ch0[0,j]
        lo[discharge[0,j]]=hi[discharge[0,j]]=dis0[0,j]
        for v,target in ((charge,ch0),(discharge,dis0)):
            total=target[:,j].sum()
            rows.constrain(zip(v[:,j],np.ones(horizon)),total,total,"same healthy-bank throughput")
    for t in range(horizon):
        for j in range(2):
            c,d,e,m=charge[t,j],discharge[t,j],energy[t,j],mode[t,j]
            prev=[] if t==0 else [(energy[t-1,j],-1.)]
            endpoint=start[j] if t==0 else 0.
            rows.constrain([(e,1.),(c,-DT*ETA),(d,DT/ETA),*prev],endpoint,endpoint,"bank balance")
            rows.constrain([(c,1.),(m,-100.)],-np.inf,0.,"charge enable")
            rows.constrain([(d,1.),(m,100.)],-np.inf,100.,"discharge enable")
            rows.constrain([(c,1.),(d,-1.),(peak,-1.)],-np.inf,-gross[t,j],"healthy terminal peak")
        for sign in (-1.,1.):
            delta=sign*(gross[t,0]-gross[t,1])
            rows.constrain([(charge[t,0],sign),(discharge[t,0],-sign),
                            (charge[t,1],-sign),(discharge[t,1],sign),(imbalance[t],-1.)],
                           -np.inf,-delta,"healthy port imbalance")
    plant=OpenPortDynamics(failed,history(day,slot))
    def decay_rate(load,bat):
        g=np.zeros(3); b=np.zeros(3)
        g[ids]=load; b[ids]=bat
        point=plant.link.solve(1000.*(g-b))
        return plant.linearization(g,b,point)
    baseline_alpha=np.array([decay_rate(g,b) for g,b in zip(gross,old)])
    for t in range(horizon):
        axes=np.eye(2)*.10
        grad=np.array([(decay_rate(gross[t],old[t]+dx)-decay_rate(gross[t],old[t]-dx))/.20 for dx in axes])
        terms=list(zip(discharge[t],grad))+list(zip(charge[t],-grad))
        tangent=baseline_alpha[t]-grad@old[t]
        rows.constrain(terms,-tangent+baseline_alpha[t],np.inf,"incumbent decay at the working point")
        rows.constrain([*terms,(decay,-1.)],-tangent,np.inf,"worst post-isolation decay")
    hi[peak]=np.max(gross-old)+1e-6
    fees=[]
    for t in range(horizon):
        for j in range(2):
            fees.extend(((charge[t,j],price[t]*DT/1000.),(discharge[t,j],-price[t]*DT/1000.)))
    reference=np.dot(-old.sum(1),price)*DT/1000.
    rows.constrain(fees,-np.inf,reference+1e-10,"original storage energy bill")
    a,l,u=rows.finalize(size)
    integral=np.zeros(size);integral[mode]=1
    opt=dict(integrality=integral,bounds=Bounds(lo,hi),constraints=LinearConstraint(a,l,u),
             options={"mip_rel_gap":1e-8,"time_limit":10.,"threads":1})
    # Exact feasible incumbent for the unmodified six issued steps. Nearly fixed
    # charge modes can make HiGHS presolve report an empty MILP at the SOC floor.
    witness=np.zeros(size)
    witness[charge],witness[discharge]=ch0,dis0
    witness[mode]=(ch0>0.)
    witness[energy]=start+np.cumsum(np.where(old>=0.,-old/ETA,-old*ETA)*DT,axis=0)
    witness[imbalance]=abs(np.diff(gross-old,axis=1)).ravel()
    witness[decay]=baseline_alpha.min()
    witness[peak]=np.max(gross-old)
    def safe_fallback(stage):
        # Check against the *original* dispatch constraints, including both
        # endpoints and the original nonlinear stability at every operating point.
        residual=float(max(np.max(l-a@witness),np.max(a@witness-u),
            max(0.,bank_floor-witness[energy].min()),max(0.,witness[energy].max()-178.),
            abs(witness[energy][-1]-day["energy"][slot+horizon-1,ids]).max()))
        if residual>2.e-6 or not np.isfinite(residual) or baseline_alpha.min()<=0.:
            raise ArithmeticError(f"Invalid recovery fallback at {slot}, port {failed}: {residual}")
        return dict(day,recovery_bank_status="verified issued schedule after "+stage,
                    recovery_bank_residual=residual)
    objective=np.zeros(size);objective[decay]=-1.
    strongest=milp(objective,**opt)
    if not strongest.success:return safe_fallback("stability solve")
    lo[decay]=baseline_alpha.min()+.75*(strongest.x[decay]-baseline_alpha.min())-1e-7
    opt["bounds"]=Bounds(lo,hi)
    objective[:]=0.;objective[peak]=1.
    ans=milp(objective,**opt)
    if not ans.success:return safe_fallback("peak solve")
    hi[peak]=ans.x[peak]+1e-6
    objective[:]=0.;objective[imbalance]=1.
    opt['bounds']=Bounds(lo,hi)
    chosen=milp(objective,**opt)
    if not chosen.success:return safe_fallback("balance solve")
    b=chosen.x[discharge]-chosen.x[charge]
    # Verify the nonlinear open-terminal plant as well as its tangent. The
    # sign restrictions above make interpolation preserve both energy budgets.
    for fraction in (1.,.5,.25,.125,0.):
        guarded=old+fraction*(b-old)
        actual=np.array([decay_rate(g,c) for g,c in zip(gross,guarded)])
        if np.all(actual>=baseline_alpha-1e-6):
            b=guarded
            break
    en=start+np.cumsum(np.where(b>=0.,-b/ETA,-b*ETA)*DT,axis=0)
    if (abs(en[-1]-day["energy"][slot+horizon-1,ids]).max()>1e-6 or
        np.min(en)<bank_floor-1e-6 or np.max(en)>178.+1e-6 or abs(b).max()>100.+1e-6 or
        abs(abs(b).sum(0)-abs(old).sum(0)).max()>1e-6 or
        np.dot(-b.sum(1),price)*DT/1000.>reference+1e-7):
        raise ArithmeticError("Postfault bank energy, cash or throughput mismatch")
    revised=dict(day);revised['battery']=day['battery'].copy();revised['energy']=day['energy'].copy()
    ix=np.ix_(np.arange(slot,slot+horizon),ids)
    revised['battery'][ix]=b;revised['energy'][ix]=en
    revised['recovery_bank_status']='optimized' if fraction>0. else 'verified issued schedule after nonlinear replay'
    return revised


def native():
    source=pd.read_csv(OUT/"r19d_m4_prefault_masks.csv")
    prepared=masks_from(source); rows=[]
    for m,tag in dict(CASES,M4=POLICY).items():
        foundation=rack_loads(tag); hist=normal(tag,save=False)
        commits={(s,j):issued_reservations(hist,s,j) for s in SLOTS for j in range(3)} if m=="M4" else {}
        for slot in SLOTS:
            for p in range(3):
                kwargs={"override":prepared[slot]} if m=="M4" else {}
                arm,route,ride,_,_=decide_fault(m,slot,p,foundation,**kwargs)
                post=balance_after_trip(foundation[3],foundation[0],p,slot,route,ride) if m=="M4" else foundation[3]
                rec=PortRecovery(tag,p,slot,6,hist,wiring=(route,ride,foundation[0]),operating_day=post,
                    checkpoint_reservation=commits.get((slot,p))).run()[0]
                rows.append(dict(rec,method=m,mask_A=arm[0],mask_B=arm[1],mask_C=arm[2],
                                 armed_racks=sum(bin(int(a)).count("1") for a in arm)))
        print(m,"native",sum(a['all_restored'] for a in rows if a['method']==m),flush=True)
    data=pd.DataFrame(rows)
    cols=['fault_slot','failed_port']
    if len(data)!=72 or data.duplicated(['method',*cols]).any():raise ArithmeticError("Missing native outage")
    for m,g in data.groupby("method"):
        masks_from(g,"fault_slot")
    data.to_csv(OUT/"m4_native_outages.csv",index=False)


def matched(refine):
    fixed=masks_from(pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9"),"fault_slot")
    name="m4_coupled_fault" if refine else "m4_prefault_only"
    records=fault_missions((POLICY,),name+"_missions.csv",policy="M4",rack_masks=fixed,
                           bank_policy=balance_after_trip if refine else None,
                           checkpoint_plan=issued_reservations if refine else None).assign(method="M4")
    if len(records)!=18 or not records.armed_racks.eq(9).all():
        raise ArithmeticError("M4 equal-nine comparison lost a case")
    records.to_csv(OUT/(name+"_cases.csv"),index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("native","baseline","matched","all"))
    stage=ap.parse_args().stage
    with threadpool_limits(1):
        if stage in ("native","all"):native()
        if stage in ("baseline","all"):matched(False)
        if stage in ("matched","all"):matched(True)
