"""Source-based Xie et al. aggregate reserve and one-second feedback on a fixed task commitment.

The day has the platform's actual committed training and inference jobs. The conditional
experiment optimizes the storage and reserve over the published six-hour horizon. It is
separate from the matched frozen-controller experiment and from full task-start MPC.
"""
from io import BytesIO
import json,zipfile
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import weibull_min,genpareto
from scipy.linalg import expm
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from inputs import DATA,OUT
from dispatch import Rows


def fit_models():
    meta=pd.read_csv(OUT/"sessions.csv")
    fitted={}
    with zipfile.ZipFile(DATA/"training.zip") as z:
        paths={obj.CRC:obj for obj in z.infolist()}
        for hw,jobs in meta[meta.split=="fit"].groupby("hardware"):
            sessions=[]
            for row in jobs.itertuples():
                df=pd.read_csv(z.open(paths[row.archive_crc32]),usecols=lambda c:c=="timestamp" or c.startswith("gpu") and c.endswith("_power_W"))
                ts=pd.to_datetime(df.timestamp,format="mixed").astype("int64").to_numpy()/1e9
                y=df.filter(like="_power_W").sum(axis=1,min_count=8).to_numpy()/1000.
                mask=np.isfinite(y)&np.isfinite(ts)
                ts=ts[mask];y=y[mask];ts-=ts[0]
                end=int(ts[-1]);ticks=np.arange(end)+.5
                sessions.append(np.interp(ticks,ts,y))
            values=np.concatenate(sessions)[:,None]
            fits=[GaussianMixture(n_components=k,random_state=20261129,n_init=3,reg_covar=1e-6).fit(values) for k in (2,3,4,5)]
            g=min(fits,key=lambda m:m.bic(values));means=g.means_.ravel()
            durations=[[] for _ in means];counts=np.zeros((len(means),len(means)))
            eps=[]
            for session in sessions:
                label=g.predict(session[:,None])
                starts=np.r_[0,np.flatnonzero(np.diff(label))+1];st=label[starts]
                for k,(state,length) in enumerate(zip(st,np.diff(np.r_[starts,len(label)]))):
                    if 0<k<len(st)-1:durations[state].append(length)
                    if k+1<len(st):counts[state,st[k+1]]+=1
                eps.extend(session-means[label])
            dur=[]
            for jj,d in enumerate(durations):
                if len(d)>=4 and np.ptp(d)>0:
                    shape,_,scale=weibull_min.fit(d,floc=0.);dur.append((shape,scale))
                else:dur.append((1.,float(np.mean(d)) if d else 1.))
                if counts[jj].sum()==0:counts[jj]=g.weights_;counts[jj,jj]=0.
            p=counts/counts.sum(1)[:,None]
            residual=np.asarray(eps);u=np.quantile(abs(residual),.95)
            tail=abs(residual)[abs(residual)>u]-u
            shape,_,scale=genpareto.fit(tail,floc=0.)
            fitted[hw]=(means,g.weights_,p,np.array(dur),residual,u,shape,scale,len(sessions))
    return fitted


def second_ramps(fitted,rng,n=24000):
    means,weights,P,dur,residual,u,shape,scale,_=fitted
    # Long independent stationary simulations give task-level ramp scenarios.
    state=rng.choice(len(means),p=weights);seq=[]
    while len(seq)<n+401:
        duration=max(1,int(np.ceil(rng.weibull(dur[state,0])*dur[state,1])))
        seq.extend([state]*min(duration,n+401-len(seq)))
        state=rng.choice(len(means),p=P[state])
    # Condition the fitted innovation law on positive electrical input at the current
    # emission state. Rejection sampling retains tail magnitudes on the admissible side.
    centers=means[np.asarray(seq)]
    series=np.empty_like(centers)
    pending=np.arange(len(centers))
    while pending.size:
        innovation=rng.choice(residual,pending.size)
        rare=abs(innovation)>u
        innovation[rare]=np.sign(innovation[rare])*(u+genpareto.rvs(shape,scale=scale,size=int(rare.sum()),random_state=rng))
        sample=centers[pending]+innovation
        good=sample>0.
        series[pending[good]]=sample[good]
        pending=pending[~good]
    return np.diff(series[400:])/.955


def scenario_inputs(models):
    from mission_waves import MissionWaves
    jobs=MissionWaves("M1")
    rng=np.random.default_rng(20261129)
    pools={k:second_ramps(v,rng) for k,v in models.items()}
    day=np.load(OUT/"day_M1.npz");coll=np.zeros((96,30))
    for slot in range(96):
        # Draw task-specific ramps from the fitted hardware population. Work for each 5 min
        # commitment contributes one third of this 15 min operating-point expectation.
        group=[{} for _ in range(3)]
        for k in range(3):
            for job in jobs.signals[3*slot+k]:
                key=(job.origin,job.port);group[k][key]=job.servers*job.amplitude(3*slot+k-job.start)
        keys=sorted(set().union(*group))
        for jid,p in keys:
            factor=sum(g.get((jid,p),0.) for g in group)/3
            coll[slot]+=factor*rng.choice(pools["B200" if p==1 else "H100"],30)
    return day,coll


def solve_risk_reserve(day,ramps,price,committed=None,observed_state=None):
    price=np.asarray(price).reshape(96,3).mean(1)/1000.
    # Engineering units: the published ramp thresholds equal 10% and 2% of rated facility power.
    rating=1250.;dt=.25;eta=np.sqrt(.85);cap=300.;energy=300.;prev=float(day["load"][0].sum())
    demand=day["load"].sum(1).reshape(96,3).mean(1)
    result=[]
    begin=0
    if committed is not None and len(committed):
        begin=len(committed)
        if begin>=96 or not np.array_equal(committed.slot15.to_numpy(),np.arange(begin)):
            raise ValueError("Invalid MPC commitment prefix")
        result.extend(committed.itertuples(index=False,name=None))
        energy=float(committed.energy_kWh.iloc[-1]);prev=float(committed.grid_kW.iloc[-1])
        if observed_state is not None:energy,prev=map(float,observed_state)
    for t in range(begin,96):
        n=min(24,96-t);ns=ramps.shape[1];nx=7*n+1+ns*n
        ix=lambda j,k:j*n+k
        peak=7*n
        def tail(k,s):return peak+1+ns*k+s
        cost=np.zeros(nx);cost[peak]=.023
        ub=Rows();eq=Rows();bounds=[(0,None)]*nx
        for k in range(n):
            step=t+k;ch,dis,e,r,grid,slack,nu=[ix(j,k) for j in range(7)]
            bounds[ch]=bounds[dis]=(0.,cap);bounds[e]=(0.,600.);bounds[r]=(.1*cap,.4*cap)
            cost[ch]=cost[dis]=.012*dt;cost[grid]=price[step]*dt
            cost[slack]=.023;cost[nu]=.05
            eq.add([grid,ch,dis],[1,-1,1],demand[step],demand[step])
            ids=[e,ch,dis];vals=[1,-dt*eta,dt/eta]
            if k:ids.append(e-1);vals.append(-1.)
            eq.add(ids,vals,0,0 if k else energy)
            ub.add([ch,r],[1,1],0,cap);ub.add([dis,r],[1,1],0,cap)
            ub.add([grid,peak],[1,-1],0,0.)
            for sign in (-1,1):
                ids=[grid,slack];vals=[sign,-1.]
                if k:ids.append(grid-1);vals.append(-sign)
                ub.add(ids,vals,0,.1*rating+(0 if k else sign*prev))
            # Empirical training quantile is the extreme-coverage requirement in this adapter.
            limit=.02*rating
            upper=float(np.quantile(abs(ramps[step]),.99))
            ub.add([r],[-1],0,limit-upper)
            for s,val in enumerate(ramps[step]):
                w=tail(k,s);cost[w]=.05/(ns*(1-.95))
                ub.add([r,nu,w],[-1,-1,-1],0,limit-abs(val))
            if step==95:bounds[e]=(300.,300.)
        solved=linprog(cost,A_ub=ub.mat(nx),b_ub=ub.h,A_eq=eq.mat(nx),b_eq=eq.h,bounds=bounds,method="highs")
        if not solved.success:raise ArithmeticError("Source reserve constraints: "+solved.message)
        x=solved.x;energy=x[ix(2,0)];reserve=x[ix(3,0)];prev=x[ix(4,0)]
        short=np.maximum(0.,abs(ramps[t])-reserve-.02*rating);var=np.quantile(short,.95,method="lower")
        cvar=min(v+np.maximum(0.,short-v).mean()/(1-.95) for v in np.unique(np.r_[0.,short]))
        result.append((t,n,30,prev,x[ix(0,0)],x[ix(1,0)],energy,reserve,1.-reserve/cap,np.quantile(abs(ramps[t]),.99),cvar))
    return pd.DataFrame(result,columns="slot15 horizon_slots scenarios grid_kW charge_kW discharge_kW energy_kWh reserve_kW zeta tail_quantile_kW CVaR95_kW".split())

def reserve_mpc():
    fit=fit_models();day,ramps=scenario_inputs(fit);price=np.load(OUT/"day_input.npz")["price"]
    solve_risk_reserve(day,ramps,price).to_csv(OUT/"reference_M1_reserve_mpc.csv",index=False)
    np.savez_compressed(OUT/"reference_M1_training_scenarios.npz",ramps=ramps)
    records={}
    for hw,(means,weights,p,dur,residual,u,shape,scale,count) in fit.items():
        records[hw]=dict(emission_means_kW=means.tolist(),mixture_weights=weights.tolist(),transition=p.tolist(),weibull=dur.tolist(),tail_threshold_kW=float(u),gpd_shape=float(shape),gpd_scale_kW=float(scale),fit_sessions=count,fit_seconds=len(residual))
    (OUT/"reference_M1_workload_fit.json").write_text(json.dumps(records,indent=2),"utf8")


def distribute_request(total,lo,hi):
    requested=np.clip(total,lo.sum(),hi.sum())
    equal=np.clip(np.full(3,requested/3.),lo,hi)
    # Project the requested total onto the three external bank intervals.
    # Reassign unused headroom if equal sharing saturates one of the banks.
    for _ in range(3):
        delta=requested-equal.sum()
        if abs(delta)<1e-10:break
        free=(hi-equal>1e-11) if delta>0 else (equal-lo>1e-11)
        if not np.any(free):break
        equal=np.clip(equal+free*delta/free.sum(),lo,hi)
    if abs(equal.sum()-requested)>1e-7:raise ArithmeticError("Feasible bank headroom was lost")
    return equal


def metered_action(src,fb,reserve,slew,incremental=False,clock=None):
    """Run the one-second external meter on the supplied commitment and task trace."""
    from broadband_task_control import chronological_bus
    from electrical import B,CELLS,FS,VDC,R_WIND
    from pcc_joint_replay import replay_windings
    from time import perf_counter
    measured_controller_s=0.
    period=round(1./src.dt);r=float(reserve);commands=[]
    model=fb.m;fb.hardware.slew=slew
    u=np.zeros_like(src.base);last=np.zeros(3);soc=src.initial_energy.copy()
    active=np.zeros(4);A,b=fb.plant.front.matrices()
    block=np.zeros((6,6));block[:4,:4]=A;block[:4,4]=b;block[4,5]=1.
    E=expm(block*src.dt);state=model.x.copy()
    obs=prior=0.;last_p=None;pbase=None;eff=np.sqrt(.85);measured=[]
    for off in range(0,src.n,period):
        # Published Eq. (44) on measured POI ramps; the separate persistent-setpoint
        # sensitivity also accounts for the BESS command already present at the meter.
        feedback_start=perf_counter()
        command_total=np.clip(obs-prior+(last.sum() if incremental else 0.),-r,r)
        prior=obs
        for i in range(off,off+period):
            # Return to the macro setpoint only as early as the common ending slew
            # constraint strictly requires. A whole last second is not discarded.
            lo=np.maximum(-fb.hardware.power-src.base_battery,-(fb.hardware.high-soc)*3600./(eff*src.dt)-src.base_battery)
            hi=np.minimum(fb.hardware.power-src.base_battery,(soc-fb.hardware.low)*3600.*eff/src.dt-src.base_battery)
            radius=slew*src.dt*(src.n-i-1)
            lo=np.maximum(np.maximum(lo,last-slew*src.dt),-radius)
            hi=np.minimum(np.minimum(hi,last+slew*src.dt),radius)
            if (lo>hi+1e-9).any():raise ArithmeticError("Incompatible bank or terminal slew condition")
            last=distribute_request(command_total,lo,hi)
            u[i]=last
            total=src.base_battery+last
            soc-=np.where(total>=0.,total/eff,total*eff)*src.dt/3600.
        measured_controller_s+=perf_counter()-feedback_start
        sl=slice(off,off+period)
        path,phi=chronological_bus(state,1000.*(src.mean+src.base[sl]),1000.*(src.base_battery+u[sl]),model.phi,src.dt,64)
        wind=replay_windings(np.c_[np.zeros(len(phi)),phi],path[:,:3])
        site=CELLS*(-B[0,1:]*VDC*path[:,:3]*phi*(1-abs(phi)/np.pi)).sum(1)/(2*np.pi*FS*1000.)+CELLS*(wind**2@R_WIND)/1000.
        for val in site:
            if pbase is None:pbase=val;last_p=0.
            d=val-pbase;slope=(d-last_p)/src.dt
            active=E[:4,:4]@active+E[:4,4]*last_p+E[:4,5]*slope
            last_p=d
        state=path[-1].copy();obs=active[0];measured.append(obs)
        commands.append((slew,off//period,prior,obs,command_total,*last))
    if clock is not None:
        clock["terminal_feedback_s"]=measured_controller_s
    return u,np.asarray(measured),commands


def feedback(incremental=False):
    from broadband_task_control import MeasuredCohort,SpectrumFeedback,replay_full
    src=MeasuredCohort("M1",168);fb=SpectrumFeedback(src)
    r=pd.read_csv(OUT/"reference_M1_reserve_mpc.csv").iloc[56].reserve_kW
    period=round(1./src.dt);rows=[];commands=[];waves={"time":(1+np.arange(src.n))*src.dt}
    # The economy dispatch remains the original platform commitment in this counterfactual;
    # the MCP reserve is applied where the posted port power and SOC leave physical headroom.
    for slew in (100.,200.,400.):
        u,measured,actions=metered_action(src,fb,r,slew,incremental)
        commands.extend(actions)
        metrics,record=replay_full(src,fb,"M1 source-based one-second feedback",src.base,True,command=u,substeps=128)
        # Comparison of changes removes the constant reference offset used by the offline meter.
        sampled=record["pcc"][period-1::period]
        meter_error=np.max(abs(np.diff(sampled[2:])-np.diff(measured[2:])))
        if meter_error>.1:raise ArithmeticError(f"Causal and independent meter ramps differ by {meter_error} kW")
        rows.append(dict(method="M1",slot=168,ramp_fraction=slew/400.,slew_kW_s=slew,reserve_kW=r,
                         external_samples=len(measured),max_meter_ramp_error_kW=meter_error,**metrics))
        prefix=str(int(slew/4))+"_M1_"
        waves[prefix+"load"]=src.base;waves[prefix+"battery"]=u
    name="reference_M1_meter_memory" if incremental else "reference_M1_causal_replay"
    cmdname="reference_M1_memory_commands" if incremental else "reference_M1_second_commands"
    np.savez_compressed(OUT/(name+".npz"),**waves)
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    pd.DataFrame(commands,columns="slew_kW_s second previous_meter_kW endpoint_meter_kW requested_kW bank_A_kW bank_B_kW bank_C_kW".split()).to_csv(OUT/(cmdname+".csv"),index=False)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if sys.argv[1]=="memory":feedback(incremental=True)
        else:{"reserve":reserve_mpc,"feedback":feedback}[sys.argv[1]]()
