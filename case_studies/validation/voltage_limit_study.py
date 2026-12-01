"""Thirty-two-bus voltage limits, paired storage recourse and branch-flow infeasibility bounds.

Branches and powers use the same 10 MVA base as network.sweep. A squared-voltage
upper bound certifies impossibility only when it lies strictly below 0.95**2.
The schedule-independent relaxation grants every slot fresh battery headroom.
"""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits
from dispatch import base, ETA
from electrical import CELLS, R_WIND, electrical_input, BusModel
from feeder_voltage_experiment import saturation, voltage_feedback
from inputs import OUT, DT
from network import case33_cached, background, sweep
from recovery import snapshot, kernel
from thermal import mission

SUPPLY=1.02
SITE=25
METHODS=("M1","M2","M3","M4ramp14")
VMIN=.95
VMAX=1.05
RATING=1250.

def relaxed_voltage_ceiling(bg,pmin,*,reactive_bg=None,source_pu=SUPPLY,node=SITE):
    bus,br=case33_cached
    parent=br[:,0].astype(int)-1
    child=br[:,1].astype(int)-1
    r,x=(br[:,2:4]/(12.66**2/10.)).T
    buspath=np.zeros((len(bus),len(br)))
    for k,(i,j) in enumerate(zip(parent,child)):
        buspath[j]=buspath[i]
        buspath[j,k]=1.
    tree=buspath[child].T
    p0=bg[:,None]*(tree@bus[child,2])[None,:]/10000.
    q_background=bg if reactive_bg is None else reactive_bg
    q0=q_background[:,None]*(tree@bus[child,3])[None,:]/10000.
    at=buspath[node-1]
    cap=RATING*VMAX/10000.
    min_p=pmin/10000.
    # On every safe trajectory all sending voltages are <=1.05. Use lower
    # bounds on the absolute sending-end powers to bound squared line current.
    imin=np.zeros_like(p0)
    # Expanded DistFlow loss coefficient on path l for loss on branch e:
    # 2(r_l r_e + x_l x_e) for a descendant, less |z_l|² when l=e.
    loss_matrix=2.*tree*(r[:,None]*r[None,:]+x[:,None]*x[None,:])-np.diag(r*r+x*x)
    linear=source_pu**2-2.*(p0*r+q0*x)@buspath.T
    common_r=buspath@(at*r)
    common_x=buspath@(at*x)
    norm=np.hypot(common_r,common_x)
    free=-cap*np.divide(common_r,norm,out=np.zeros_like(norm),where=norm>0)
    best_p=np.maximum(min_p[:,None],free[None,:])
    best_q=np.sqrt(np.maximum(0.,cap**2-best_p**2))
    optimistic=linear+2.*(best_q*common_x-best_p*common_r)
    upper=optimistic.copy()
    for _ in range(18):
        # If a safe solution existed, its sending voltage and hence the
        # denominator of each line-current square could not exceed this bound.
        vmax2=np.minimum(VMAX**2,upper[:,parent])
        if np.any(vmax2<=0.):raise ArithmeticError("Invalid relaxation")
        p_floor=p0+at*min_p[:,None]+(imin*r)@tree.T
        q_floor=q0-at*cap+(imin*x)@tree.T
        improved=(np.maximum(0.,p_floor)**2+np.maximum(0.,q_floor)**2)/vmax2
        imin=np.maximum(imin,improved)
        upper=optimistic-imin@loss_matrix.T@buspath.T
    return np.sqrt(np.maximum(0.,upper))

def minimum_task_power(jobs,inputs,idle,active):
    from dispatch import profiles
    floor=(24.*idle+np.array([12.,15.,12.])+.86*active*inputs["inference"]).sum(1)
    for job in jobs.itertuples():
        shape,_=profiles(job)
        first=job.release;last=min(len(floor)-job.duration,first+job.slack)
        # In the overlap of all admissible start windows this gang is
        # executing on some port. Relax placement and take its lowest demand.
        for t in range(last,first+job.duration):
            floor[t]+=job.nodes*min(active)*min(shape[t-last:t-first+1])
    return floor

def secure_import_limits(bg):
    # In this site and source condition the limiting band is undervoltage.
    # Search the AC loadability at saturated positive Q and verify all upper
    # voltage and line limits at every usable P-cap point.
    def eval_at(p):
        q=saturation(p,np.full(len(p),1600.),bg,SITE,SUPPLY)
        v,i,_=sweep(bg,p,q,SITE,vsub=SUPPLY)
        return v[:,1:].min(1),v.max(1),i.max(1)
    lo=np.full(len(bg),-650.);hi=np.full(len(bg),950.)
    vlo=eval_at(lo)[0];vhi=eval_at(hi)[0]
    for _ in range(25):
        mid=(lo+hi)/2
        ok=eval_at(mid)[0]>=VMIN+3.e-7
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    v,top,amps=eval_at(lo)
    interior=(vlo>=VMIN+3.e-7)&(vhi<VMIN+3.e-7)
    if np.any(top[interior]>VMAX+1e-7) or np.any(amps[interior]>300.) or np.any(abs(v[interior]-VMIN)>1e-5):
        raise ArithmeticError("Minimum-voltage root does not satisfy the complete feeder limits")
    # Always/never safe slots still use a finite cap beyond the attainable
    # range of three 100 kW storage converters and the given workloads.
    return lo

def schedule(load,price,p_cap,reserve,loss_estimate,min_energy=None,survivor_floor=None):
    n=len(load)
    # Each row has per-port charge, discharge and end energy, plus one binary
    # violation indicator. A single avoided 5 min violation outranks the
    # entire variation in possible energy and throughput costs over the day.
    size=10*n
    lower=np.zeros(size);upper=np.full(size,np.inf);cost=np.zeros(size);integer=np.zeros(size,int)
    rr=[];cc=[];vv=[];row_lo=[];row_hi=[]
    def add(terms,lb=-np.inf,ub=np.inf):
        for k,v in terms:rr.append(len(row_lo));cc.append(k);vv.append(v)
        row_lo.append(lb);row_hi.append(ub)
    for t in range(n):
        charge=10*t+np.arange(3);discharge=charge+3;energy=charge+6;bad=10*t+9
        upper[charge]=upper[discharge]=100.
        cost[charge]=DT*(price[t]/1000.+.012);cost[discharge]=DT*(-price[t]/1000.+.012)
        lower[energy]=np.maximum(reserve,min_energy[t]) if min_energy is not None else reserve
        upper[energy]=178.
        if t==n-1:lower[energy]=upper[energy]=100.
        upper[bad]=1.;integer[bad]=1
        cost[bad]=1.+2*300*n*DT*(max(abs(price))/1000.+.012)
        for j in range(3):
            terms=[(energy[j],1),(charge[j],-DT*ETA),(discharge[j],DT/ETA)]
            if t:terms.append((energy[j]-10,-1))
            add(terms,0. if t else 100.,0. if t else 100.)
            add([(charge[j],1.),(discharge[j],-1.)],ub=450.-load[t,j])
        if survivor_floor is not None:
            for failed in range(3):
                healthy=[j for j in range(3) if j!=failed]
                requirement=survivor_floor[t,failed]
                add([(energy[j],1.) for j in healthy],lb=requirement)
                if t:add([(energy[j]-10,1.) for j in healthy],lb=requirement)
                elif requirement>200.:raise ValueError("Initial survivor bank energy is insufficient")
        net=[(j,1.) for j in charge]+[(j,-1.) for j in discharge]
        add(net+[(bad,-1800.)],ub=p_cap[t]-load[t].sum()-loss_estimate[t])
    matrix=coo_matrix((vv,(rr,cc)),shape=(len(row_lo),size)).tocsr()
    res=milp(cost,integrality=integer,bounds=Bounds(lower,upper),
        constraints=LinearConstraint(matrix,row_lo,row_hi),options={"time_limit":55.,"mip_rel_gap":1.e-6})
    if res.x is None:raise ArithmeticError("No feasible voltage-recourse schedule")
    z=res.x.reshape(n,10);ch,dis,en=z[:,:3],z[:,3:6],z[:,6:9]
    if np.max(np.minimum(ch,dis))>1.e-6:
        raise ArithmeticError("Simultaneous charge and discharge")
    return dis-ch,en,res.mip_gap

def trajectory(method,tag,load,bat,en,native,bg,price,seats,pending,inference,issued=False):
    rms=np.array([electrical_input(p*1000.)[1] for p in load-bat])
    temp,chip,_,_,_=mission(rms)
    loss=CELLS*(4.*chip+R_WIND*rms**2).sum(1)/1000.
    if issued:
        from commutation_losses import CellThermal,Curves
        from electrical import flow_phi
        from rack_transfer import TransferEquipment
        meter=CellThermal(Curves())
        chip_T=[];physical=[]
        for w in load-bat:
            state=meter.advance(flow_phi(w*1000.),300.)
            physical.append(CELLS*(state.losses.semiconductor.sum()+np.dot(R_WIND,state.losses.rms**2))/1000.)
            chip_T.append(state.temperature.max(axis=1))
        loss=np.asarray(physical)+9*TransferEquipment().armed_standby_w/1000.
        temp=np.asarray(chip_T)
    p=(load-bat).sum(1)+loss
    q=voltage_feedback(p,native,bg,SITE,SUPPLY)
    v,amps,_=sweep(bg,p,q,SITE,vsub=SUPPLY);vl=v[:,1:]
    over=np.maximum(0.,vl.max(1)-VMAX);under=np.maximum(0.,VMIN-vl.min(1))
    decay=np.array([BusModel(w*1000.,b*1000.).alpha for w,b in zip(load,bat)])
    margins=np.full(len(load),np.nan)
    if method=="M4ramp14":
        for t in range(len(load)):
            row=[]
            for port in range(3):
                available=(en[t-1] if t else np.full(3,100.)) if issued else en[t]
                initial_T=(temp[t-1,1:] if t else np.full(3,38.)) if issued else temp[t,1:]
                cap,e,h,debt=snapshot(port,seats[t],available,initial_T,pending[t,port],inference[t])
                row.append(kernel(cap)[0,e,h,0]-debt)
            margins[t]=min(row)
    ok=(rms<=np.array([38.,28.,28.,28.])+1e-8).all() and temp.max()<=88. and decay.min()>0. and amps.max()<300.
    if np.max(np.hypot(p,q)-RATING*v[:,SITE-1])>.002:raise ArithmeticError("AFE overcurrent")
    reserve=43. if method==METHODS[-1] else 28.
    if en.min()<reserve-1e-5 or en.max()>178.+1e-5 or max(abs(en[-1]-100.))>1e-5:
        raise ArithmeticError("Energy infeasibility")
    if method==METHODS[-1]:ok=ok and margins.min()>=0
    bad=under+over>1.e-7
    ledger=pd.DataFrame(dict(method=method,candidate=tag,slot=np.arange(len(load)),node=SITE,
            P_kW=p,Q_delivered_kvar=q,minimum_pu=vl.min(1),maximum_pu=vl.max(1),
            maximum_abs_dev_pu=abs(vl-1.).max(1),voltage_violation=bad.astype(int),
            peak_line_A=amps.max(1),limiting_bus=vl.argmin(1)+2,minimum_decay_s=decay,
            peak_junction_C=temp.max(1),recovery_margin=margins))
    fee=DT*np.sum(p*price/1000.+.012*abs(bat).sum(1))
    return ledger,loss,(not ok,int(bad.sum()),float(np.sum(under+over)),float(fee))

def run(issued=False):
    from requalified_normal import CASES
    prefix="issued_" if issued else ""
    bg=background();jobs,di,idle,active=base()
    mandatory=minimum_task_power(jobs,di,idle,active)
    pmin=mandatory-300.
    ceiling=relaxed_voltage_ceiling(bg,pmin)
    cap=secure_import_limits(bg)
    witness=ceiling[:,1:].argmin(1)+2
    proof=pd.DataFrame(dict(slot=np.arange(len(bg)),minimum_possible_import_kW=pmin,
        limiting_bus=witness,voltage_ceiling_pu=ceiling[np.arange(len(bg)),witness-1],
        secure_import_cap_kW=cap))
    proof["necessarily_violated"]=proof.voltage_ceiling_pu<VMIN-1e-9
    proof.to_csv(OUT/(prefix+"feeder_unavoidable_voltage.csv"),index=False)
    ledger=[];picked=[];candidates=[];commands={}
    for method in METHODS:
        label=method[:2];tag=CASES[label] if issued else method
        d=np.load(OUT/f"day_{tag}.npz");load=d["load"];price=di["price"]
        if int(d["node"])!=SITE:raise ValueError("Feeder topology changed")
        tables=[];weights=[];schedules=[]
        def assess(tag,bat,en):
            table,loss,score=trajectory(method,tag,load,bat,en,d["q"],bg,price,d["seats"],d["pending"],di["inference"],issued=issued)
            if ((~table.voltage_violation.astype(bool))&proof.necessarily_violated).any():raise ArithmeticError("Feasible point contradicts analytical bound")
            tables.append(table);weights.append(score);schedules.append((bat,en))
            candidates.append((method,tag,not score[0],5*score[1],score[2]*DT,score[3]))
            return loss
        loss=assess("Native",d["battery"],d["energy"])
        from dispatch import energy_dispatch
        signal=(bg-bg.min())/np.ptp(bg);amp=np.max(abs(price-np.median(price)))
        for weight in (1.,2.):
            law="M4" if method==METHODS[-1] else method
            b,e=energy_dispatch(load,price+weight*amp*signal,law)
            assess("Price "+str(int(weight)),b,e)
        if np.any(load.sum(1)<mandatory-1.e-7):raise ArithmeticError("Mandatory workload lower bound is invalid")
        # Use exactly the same recourse objective, stopping rule and initially
        # estimated conversion loss for each method. Retain every candidate.
        for k in range(3):
            b,e,gap=schedule(load,price,cap,43. if method==METHODS[-1] else 28.,loss+1.)
            loss=assess("AC import limit "+str(k+1),b,e)
            if (weights[-1][1]==weights[-2][1] and k>=1):break
        pos=min(range(len(tables)),key=lambda i:weights[i])
        if weights[pos][0]:raise ArithmeticError("All recourse candidates failed")
        out=tables[pos].copy()
        out["method"]="M4" if method==METHODS[-1] else method
        picked.append(out);ledger.extend(tables)
        commands[label+"_battery"],commands[label+"_energy"]=schedules[pos]
        print(method,out.candidate.iloc[0],5*int(out.voltage_violation.sum()),"min",flush=True)
    if issued:np.savez_compressed(OUT/"issued_feeder_duration_actions.npz",**commands)
    pd.concat(picked).to_csv(OUT/(prefix+"feeder_duration_dispatch.csv"),index=False)
    pd.DataFrame(candidates,columns="method candidate hardware_and_recovery_admissible violation_min integrated_violation_puh purchase_throughput_USD".split()).to_csv(OUT/(prefix+"feeder_duration_candidates.csv"),index=False)
    print("Analytical lower bound on violation duration",5*int(proof.necessarily_violated.sum()),"min",flush=True)

if __name__=="__main__":
    with threadpool_limits(1):run()
