"""Integer task startup, checkpoint inventory, electrothermal dispatch and fault recourse.
The finite configuration layer is solved with HiGHS. Every selected integer schedule is
subsequently replayed through the nonlinear bridge, thermal and AC network models.
"""
import time,sys,json,warnings
import numpy as np,pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint,linprog
from scipy.sparse import coo_matrix, vstack
from inputs import DATA,OUT,NT,DT,writej
from electrical import electrical_input,BusModel
from thermal import mission
from recovery import kernel,snapshot,replay,H
from network import sweep,select_node,background
ETA=np.sqrt(.85); AMBIENT=38.; METHODS=['M1','M2','M3','M4']
def base():
    j=pd.read_csv(OUT/'jobs.csv');di=np.load(OUT/'day_input.npz')
    c=json.loads((OUT/'mapping_coefficients.json').read_text())
    pars=np.array([c[h+'_idle_active_kW'] for h in ['H100','B200','H100']])
    idle=(pars[:,0]+np.array([1.1,1.4,1.1]))/.955
    active=(pars[:,1]-pars[:,0])/.955
    return j,di,idle,active
def profiles(job):
    step=np.arange(job.duration);cp=(step+1)%job.checkpoint==0
    factor=np.where(cp,.65,1.);factor[0]=.72
    return factor,((step+1)%job.checkpoint)*(step<job.duration-1)
class Rows:
    def __init__(self):self.r=[];self.c=[];self.v=[];self.l=[];self.h=[]
    def add(self,cols,vals,lo,hi):
        self.r.extend([len(self.l)]*len(cols));self.c.extend(cols);self.v.extend(vals);self.l.append(lo);self.h.append(hi)
    def mat(self,n):return coo_matrix((self.v,(self.r,self.c)),shape=(len(self.l),n)).tocsr()
def assignment(method, cohort_size=None, output_file=None, budget_s=70., site_power_caps=None, starting_plan=None, price_override=None, movable_jobs=None, certify_lp=False, return_model=False):
    jobs,di,idle,active=base();typ=di['inference'];price=di['price'] if price_override is None else np.asarray(price_override)
    if price.shape!=(NT,) or not np.all(np.isfinite(price)):raise ValueError('Day-ahead tariff must cover 288 slots')
    if movable_jobs is not None and starting_plan is None:raise ValueError('Committed jobs need their issued placements')
    if cohort_size is not None:
        if not 1 <= cohort_size <= len(jobs):
            raise ValueError("Cohort size outside the recorded population.")
        chosen = np.rint(np.linspace(0, len(jobs)-1, cohort_size)).astype(int)
        jobs = jobs.iloc[chosen].reset_index(drop=True)
    options=[];cost=[];rows=Rows();seat=[[[] for _ in range(3)] for _ in range(NT)]
    start_clock=time.perf_counter();session=OUT/('assign_'+method+'.npz') if output_file is None else output_file
    for j,a in enumerate(jobs.itertuples()):
        ix=[];phase,rollback=profiles(a)
        affects_window=site_power_caps is None or any(a.release<=t<min(NT,a.release+a.slack+a.duration) for t in site_power_caps)
        for p in range(3):
            for s in range(a.release,min(NT-a.duration,a.release+a.slack)+1):
                if starting_plan is not None and (not affects_window or (movable_jobs is not None and j not in movable_jobs)) and (p!=starting_plan[j,1] or s!=starting_plan[j,2]):
                    continue
                v=len(cost);ix.append(v);options.append((j,p,s))
                # All jobs preserve their work and execution length; port differences enter electrical energy.
                energy=(price[s:s+a.duration]*phase*active[p]*a.nodes).sum()*DT/1000
                delay=(s-a.release)*a.nodes*.005
                move=(p!=a.home)*a.nodes*(.032 if method!='M2' else .010)
                cost.append(energy+delay+move)
                for h in range(a.duration):seat[s+h][p].append((v,a.nodes,a.nodes*rollback[h],a.nodes*phase[h]))
        rows.add(ix,[1]*len(ix),1,1)
    nopt=len(cost)
    # Convex nodal stress/risk epigraph; it is part of the optimization, detailed stress is replayed later.
    cost.extend([(.012 if method in ['M3','M4'] else .002 if method=='M1' else .0001)]*(3*NT))
    def tail(t,p):return nopt+3*t+p
    if method=="M4":
        capacities=np.arange(4,11)
        Ks=np.array([kernel(int(c))[0,8,4,0] for c in capacities])
        beta=np.min(Ks-H*capacities)
    for t in range(NT):
        for p in range(3):
            a=seat[t][p];ix=[x[0] for x in a];nr=[x[1] for x in a]
            rows.add(ix,nr,0,24-typ[t,p])
            for cap in [4,10,16,21]:
                rows.add(ix+[tail(t,p)],[n*(1+cap/6) for n in nr]+[-1],-np.inf,cap*cap/12-typ[t,p]*(1+cap/6))
            if method=='M4':
                good=[q for q in range(3) if q!=p]
                healthy=[x for k in good for x in seat[t][k]]
                # Worst thermal class. Integer-floor lower affine bound for cap=4..10.
                extra=typ[t,good].sum()
                rows.add([x[0] for x in healthy],[x[1] for x in healthy],-np.inf,40-extra)
                rows.add(ix+[x[0] for x in healthy],[.25*(x[1]+x[2]) for x in a]+[H*x[1]/2 for x in healthy],-np.inf,H*(48-1-extra)/2+beta-typ[t,p])
                rows.add(ix,[.25*(x[1]+x[2]) for x in a],-np.inf,Ks[-1]-typ[t,p])
    if site_power_caps is not None:
        base_kw=24*idle+np.array([12.,15.,12.])+.86*typ*active
        for t,cap_kw in site_power_caps.items():
            options_at_t=[(v,k*active[p]) for p in range(3) for v,_,_,k in seat[t][p]]
            rows.add([v for v,_ in options_at_t],[k for _,k in options_at_t],-np.inf,cap_kw-base_kw[t].sum())
    mat=rows.mat(len(cost));bounds=Bounds(np.zeros(len(cost)),np.r_[np.ones(nopt),np.full(3*NT,np.inf)])
    # Use one published admissible gap and budget for all four cases. Save achieved bounds.
    options_h={'time_limit':budget_s,'mip_rel_gap':.014,'presolve':True,'threads':1,'random_seed':1129}
    if return_model:
        return options,np.asarray(cost),mat,rows,bounds,options_h
    if certify_lp:
        from m4_placement_solver import solve
        res=solve(cost,nopt,mat,rows,bounds,options_h,options,starting_plan,admit_seed=certify_lp=="witness")
    else:
        res=milp(cost,integrality=np.r_[np.ones(nopt),np.zeros(3*NT)],bounds=bounds,constraints=LinearConstraint(mat,rows.l,rows.h),options=options_h)
    if res.x is None:raise RuntimeError(method+' integer schedule: '+res.message)
    ix=np.flatnonzero(res.x[:nopt]>.5)
    if len(ix)!=len(jobs):raise RuntimeError('Incomplete integer schedule')
    plan=np.array(options)[ix];order=np.argsort(plan[:,0]);plan=plan[order]
    np.savez_compressed(session,plan=plan,objective=res.fun,solver_bound=res.mip_dual_bound,solver_gap=res.mip_gap,seconds=time.perf_counter()-start_clock,nvar=len(cost),nrow=len(rows.l),nnz=mat.nnz)
    print(method,'integer trajectory',len(plan),res.mip_gap,flush=True)
    return plan
def energy_dispatch(power,price,method,bank_limits=None,survivor_floor=None,aggregate_target=None,min_bank_kWh=None,committed_battery=None,ramp_envelope_kw=None,merge_floor_rows=False,net_import_cap=None):
    # Loss- and ramp-aware multiport storage, cyclic energy state, shared converter current.
    # LP on the convex charge/discharge envelope is independently checked for exclusivity.
    n,p=power.shape;nv=9*n+n
    def j(k,t,i):return k*3*n+3*t+i
    lower=np.zeros(nv);upper=np.full(nv,np.inf);obj=np.zeros(nv);eq=Rows();ineq=Rows()
    if net_import_cap is not None:
        net_import_cap=np.asarray(net_import_cap,float)
        if net_import_cap.shape!=(n,) or not np.isfinite(net_import_cap).all():
            raise ValueError("The DC import cap must be a finite kW value per interval")
    for t in range(n):
        for i in range(p):
            ch,dis,e=[j(k,t,i) for k in range(3)]
            upper[ch]=upper[dis]=100. if bank_limits is None else float(bank_limits[t])
            if aggregate_target is not None:
                # All banks track the sign of the issued aggregate M1 setpoint.
                if aggregate_target[t]>=-1.e-9:upper[ch]=0.
                if aggregate_target[t]<=1.e-9:upper[dis]=0.
            upper[e]=178;lower[e]=(43 if method=='M4' and survivor_floor is None else 28) if min_bank_kWh is None else min_bank_kWh
            obj[ch]=DT*(price[t]/1000+.012);obj[dis]=DT*(-price[t]/1000+.012)
            ix=[e,ch,dis];coef=[1,-DT*ETA,DT/ETA]
            if t:ix.append(j(2,t-1,i));coef.append(-1)
            eq.add(ix,coef,100 if t==0 else 0,100 if t==0 else 0)
            # Explicit module branch capacity, same physical box for all methods.
            ineq.add([ch,dis],[1,-1],-np.inf,450-power[t,i])
        if net_import_cap is not None:
            bank_ix=[j(k,t,i) for k in (0,1) for i in range(p)]
            ineq.add(bank_ix,[1.]*p+[-1.]*p,-np.inf,net_import_cap[t]-power[t].sum())
        if survivor_floor is not None:
            for failed in range(3):
                healthy=[b for b in range(3) if b!=failed]
                if merge_floor_rows:
                    adjacent=min(t+1,n-1)
                    floor=max(survivor_floor[t,failed],survivor_floor[adjacent,failed])
                    ineq.add([j(2,t,b) for b in healthy],[-1.,-1.],-np.inf,-floor)
                else:
                    for boundary in ([t-1,t] if t else [0]):
                        ineq.add([j(2,boundary,b) for b in healthy],[-1.,-1.],-np.inf,-survivor_floor[t,failed])
                if t==0 and survivor_floor[t,failed]>200.:raise ValueError("Initial state outside recovery domain")
        if aggregate_target is not None:
            ix=[j(k,t,i) for k in (0,1) for i in range(3)]
            for sg in (-1.,1.):
                ineq.add(ix+[9*n+t],list(sg*np.r_[-np.ones(3),np.ones(3)])+[-1.],-np.inf,sg*aggregate_target[t])
        obj[9*n+t]=.014 if method in ['M3','M4'] else .023 if method=='M1' else .001
        if ramp_envelope_kw is not None:
            if aggregate_target is not None or not np.isfinite(ramp_envelope_kw) or ramp_envelope_kw<=0:
                raise ValueError("A ramp envelope must be positive and used with direct aggregate ramp control")
            upper[9*n+t]=ramp_envelope_kw
            obj[9*n+t]=0.
        if t and aggregate_target is None:
            base=power[t].sum()-power[t-1].sum()
            ix=[j(k,z,i) for z in (t,t-1) for k in (0,1) for i in range(3)]
            co=np.repeat([1,-1,-1,1],3).tolist()
            for sg in [-1,1]:ineq.add(ix+[9*n+t],[v*sg for v in co]+[-1],-np.inf,-sg*base)
    for i in range(3):eq.add([j(2,n-1,i)],[1],100,100)
    if committed_battery is not None:
        past=np.asarray(committed_battery,float)
        if past.ndim!=2 or past.shape[1]!=3 or len(past)>n or not np.isfinite(past).all():
            raise ValueError("Malformed committed controls")
        for t,row in enumerate(past):
            for i,v in enumerate(row):
                for k,val in enumerate((max(0.,-v),max(0.,v))):
                    index=j(k,t,i)
                    if val>upper[index]+1.e-6:raise ValueError("Committed command exceeds installed limit")
                    lower[index]=upper[index]=val
    res=linprog(obj,A_ub=ineq.mat(nv),b_ub=ineq.h,A_eq=eq.mat(nv),b_eq=eq.h,bounds=list(zip(lower,upper)),method='highs')
    if not res.success:raise RuntimeError(res.message)
    ch,dis,e=res.x[:9*n].reshape(3,n,3)
    ambiguous=set()
    while np.max(np.minimum(ch,dis))>1e-6:
        from scipy.sparse import hstack
        ambiguous.update(map(tuple,np.argwhere(np.minimum(ch,dis)>1e-6)))
        keys=sorted(ambiguous);count=len(keys);turn=Rows()
        for k,(slot,port) in enumerate(keys):
            limit=upper[j(0,slot,port)];binary=nv+k
            turn.add([j(0,slot,port),binary],[1.,-limit],-np.inf,0.)
            turn.add([j(1,slot,port),binary],[1.,limit],-np.inf,limit)
        linear=vstack((eq.mat(nv),ineq.mat(nv)),format="csr")
        full=vstack((hstack((linear,coo_matrix((linear.shape[0],count)))),turn.mat(nv+count)),format="csr")
        ans=milp(np.r_[obj,np.zeros(count)],integrality=np.r_[np.zeros(nv),np.ones(count)],
                 bounds=Bounds(np.r_[lower,np.zeros(count)],np.r_[upper,np.ones(count)]),
                 constraints=LinearConstraint(full,np.r_[eq.l,ineq.l,turn.l],np.r_[eq.h,ineq.h,turn.h]),
                 options={"threads":1,"mip_rel_gap":1.e-7})
        if ans.x is None:raise ArithmeticError("Storage exclusive-mode solve: "+str(ans.message))
        ch,dis,e=ans.x[:9*n].reshape(3,n,3)
    return dis-ch,e
def replay_day(method,plan,fixed_storage=None,fixed_reactive=None,destination=None,phase_adjustment=None,operating_only=False,inference_busy=None):
    jobs,di,idle,active=base(); inf=di['inference']; price=di['price']
    seats=inf.copy()
    phases=inf.astype(float)*.86
    if inference_busy is not None:
        busy=np.asarray(inference_busy,dtype=float)
        if busy.shape!=inf.shape or not np.isfinite(busy).all() or np.any((busy<0)|(busy>1)):
            raise ValueError("Expected the occupied fraction of each reserved pool per slot")
        phases*=busy
    pending=np.zeros_like(inf);delivery=np.zeros((NT,3));migration=np.zeros(NT);delay=np.zeros(NT)
    for (j,p,s),a in zip(plan,jobs.itertuples()):
        ph,roll=profiles(a);idx=s+np.arange(a.duration)
        seats[idx,p]+=a.nodes;phases[idx,p]+=ph*a.nodes;pending[idx,p]+=roll*a.nodes
        saved=0
        for h in range(a.duration):
            if (h+1)%a.checkpoint==0 or h==a.duration-1:
                delivery[s+h,p]+=(h+1-saved)*a.nodes;saved=h+1
        migration[s]+=(p!=a.home)*a.nodes*6.4;delay[s]+=(s-a.release)*a.nodes
    assert seats.max()<=24 and np.isclose(delivery.sum(),(jobs.duration*jobs.nodes).sum())
    if phase_adjustment is not None:
        delta=np.asarray(phase_adjustment,dtype=float)
        if delta.shape!=phases.shape or not np.isfinite(delta).all() or not np.allclose(delta.sum(0),0.,atol=1e-8):
            raise ValueError("A compute-time shift must preserve useful work on each port")
        phases+=delta
        if phases.min() < -1e-8 or np.max(phases-seats)>1e-8:
            raise ArithmeticError("A shifted compute interval exceeds its reserved servers")
    load=idle*24+active*phases+np.array([12,15,12])
    bat,e=energy_dispatch(load,price,method) if fixed_storage is None else fixed_storage
    net=load-bat;ph=[];rms=[];loss=[];alph=[];mus=[];pgrid=[]
    for row in net:
        v,i,l=electrical_input(row*1e3);ph.append(v);rms.append(i);loss.append(l)
    temp,chip,dam,sink,cycles=mission(rms)
    loss=(4*chip+np.array([.016,.021,.024,.019])*np.asarray(rms)**2)*45/1000
    pgrid=net.sum(axis=1)+loss.sum(axis=1)
    fares=np.array([(price*pgrid).sum()*DT/1000,.005*delay.sum(),.005*migration.sum(),.012*np.abs(bat).sum()*DT,.25*dam.sum()])
    if operating_only:
        return dict(seats=seats,pending=pending,saved=delivery,load=load,battery=bat,energy=e,phase=np.asarray(ph),
                    rms=np.asarray(rms),fees=fares,pg=pgrid)
    frequencies=np.geomspace(.15,600,29)
    for pp,bb in zip(load,bat):
        mod=BusModel(pp*1000,bb*1000);alph.append(mod.alpha)
        mu=mod.minimum_return_difference(frequencies) if method=="M4" else min(mod.nodal(f)[1] for f in frequencies)
        mus.append(mu)
    n,selected=select_node();bg=background()
    # Optimize the feeder voltage least-squares term and AFE current loss by Newton updates from AC solutions.
    q=np.zeros(NT) if fixed_reactive is None else np.asarray(fixed_reactive).copy()
    smax=1250.
    for _ in range(10 if fixed_reactive is None else 0):
        vv=sweep(bg,pgrid,q,n)[0]; vp=sweep(bg,pgrid,q+1,n)[0];du=vp-vv
        weight=1. if method in ['M3','M4'] else .85
        dq=-((vv-1)*du).sum(axis=1)/(np.sum(du*du,axis=1)+1.2e-9/weight)
        qlim=np.sqrt(np.maximum(0,(smax*vv[:,n-1])**2-pgrid**2))
        qn=np.clip(q+dq,-qlim,qlim)
        if np.max(abs(qn-q))<.005:break
        q=qn
    vv,ic,_=sweep(bg,pgrid,q,n)
    result=dict(seats=seats,pending=pending,saved=delivery,load=load,battery=bat,energy=e,phase=ph,rms=rms,loss=loss,Tj=temp,damage=dam,sink=sink,alpha=alph,mu=mus,pg=pgrid,q=q,v=vv,iline=ic,fees=fares,migration=migration,delay=delay,node=n)
    if inference_busy is not None:
        result["inference_busy"]=busy
    target=OUT/('day_'+method+'.npz') if destination is None else destination
    np.savez_compressed(target,**result)
    return result
def faults(method):
    x=np.load(OUT/('day_'+method+'.npz'));inp=np.load(OUT/'day_input.npz')
    rows=[];paths=[]
    for t in [48,96,144,168,216,252]:
        for port in range(3):
            args=snapshot(port,x['seats'][t],x['energy'][t],x['Tj'][t,1:],x['pending'][t,port],inp['inference'][t])
            cap,e,h,d=args;tab=kernel(cap)
            for index in range(64):
                shock=[(index>>k)&1 for k in range(H)];p=replay(cap,e,h,d,shock,tab)
                rows.append([t,port,index,*args,tab[0,e,h,0],p[-1,0],p[:,4].sum(),p[:,5].sum(),int(next((k for k in range(1,H+1) if np.all(p[k:,0]==0)),H+1))])
                paths.append(p)
    df=pd.DataFrame(rows,columns=['slot','port','path','capacity','energy_units','heat_class','debt','kernel','end_debt','bursts','launches','recovery_step'])
    df.to_csv(OUT/('fault_'+method+'.csv'),index=False);np.savez_compressed(OUT/('paths_'+method+'.npz'),paths=paths)
def run(method):
    plan=assignment(method);x=replay_day(method,plan);faults(method);print(method,'end-to-end complete, min voltage',float(x['v'].min()),flush=True)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):run(sys.argv[1])
