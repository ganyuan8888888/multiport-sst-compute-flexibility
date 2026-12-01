"""Matched dynamic and steady experiments for result figures R2–R5 (all powers in SI)."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig,expm
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from electrical import B,C,CELLS,FS,KI,KP,L,R_WIND,TAUL,TAUS,VDC,BusModel,exact_cycle,flow_phi,terminal,device
from inputs import OUT
from sampled_ports import port_derivatives,state_matrices


def local_state(demand,battery):
    phase=flow_phi(demand-battery)
    reference=np.full(3,VDC)
    a,b=state_matrices(demand,battery,phase[1:],reference)
    return phase,a,b


def continuation(evals,evecs,new_evals,new_evecs):
    overlap=abs(evecs.conj().T@new_evecs)
    overlap/=np.linalg.norm(evecs,axis=0)[:,None]*np.linalg.norm(new_evecs,axis=0)[None,:]
    distance=abs(evals[:,None]-new_evals[None,:])/np.maximum(1.,abs(evals)[:,None]+abs(new_evals)[None,:])
    rows,perm=linear_sum_assignment(distance+.18*(1-np.minimum(1.,overlap)))
    if not np.array_equal(rows,np.arange(len(evals))):
        raise ArithmeticError("An eigenmode disappeared in the continuation.")
    return new_evals[perm],new_evecs[:,perm]


def workpoint_sweep(tag="M4",prefix=""):
    d=np.load(OUT/f"day_{tag}.npz")
    storage=d["battery"][168]*1000.
    net3=float((d["load"][168]-d["battery"][168])[2]*1000.)
    xa=np.linspace(20e3,420e3,65)
    xb=np.linspace(20e3,420e3,65)
    rms=np.empty((len(xb),len(xa),4))
    decay=rms[:,:,0].copy()
    phase=rms.copy()
    for j,b in enumerate(xb):
        for i,a in enumerate(xa):
            net=np.array([a,b,net3])
            phi,mat,_=local_state(net+storage,storage)
            phase[j,i]=phi
            _,rms[j,i]=exact_cycle(phi/(2*np.pi),np.full(4,VDC))
            decay[j,i]=-np.max(np.linalg.eigvals(mat).real)
    if np.min(rms)<=0 or np.any(~np.isfinite(decay)):
        raise ArithmeticError("A surveyed operating point is outside the solved branch.")
    bidir=np.linspace(-350e3,350e3,71)
    primary=np.empty((len(bidir),len(bidir)))
    for j,pb in enumerate(bidir):
        for i,pa in enumerate(bidir):
            field=flow_phi(np.array([pa,pb,net3]))
            primary[j,i]=exact_cycle(field/(2*np.pi),np.full(4,VDC))[1][0]
    x=np.linspace(35e3,355e3,97)
    modes=[]
    highest_current=[]
    slack=[]
    dc=np.full(4,VDC)
    scale=np.r_[np.ones(3),np.full(3,.035),np.full(6,8.)]
    for n,p in enumerate(x):
        net=np.array([p,390e3-p,net3])
        ph,mat,_=local_state(net+storage,storage)
        normalized=mat*scale[None,:]/scale[:,None]
        ev,vec=eig(normalized)
        if n==0:
            order=np.lexsort((ev.imag,ev.real))
            ev,vec=ev[order],vec[:,order]
        else:
            ev,vec=continuation(prev,prev_vectors,ev,vec)
        err=np.linalg.norm(normalized@vec-vec*ev[None,:],axis=0)/(np.linalg.norm(normalized)*np.linalg.norm(vec,axis=0))
        if err.max()>1.e-10:
            raise ArithmeticError("Continuation failed eigenpair residual check.")
        prev,prev_vectors=ev,vec
        cur=exact_cycle(ph/(2*np.pi),dc)[1]
        highest_current.append(cur)
        slack.append(np.array([38.,28.,28.,28.])-cur)
        modes.append(ev)
    inc=np.linspace(-.23,.28,121)
    base=flow_phi((d["load"][168]-d["battery"][168])*1000.)
    phis=np.repeat(base[None,:],len(inc),axis=0)
    phis[:,1]+=inc
    power=np.array([terminal(ph)*CELLS for ph in phis])
    if np.max(abs(power.sum(axis=1)))>1.e-6:
        raise ArithmeticError("Sweep violates four-port power balance.")
    grid=np.geomspace(.18,440.,137)
    freq=[]
    mu=[]
    for p in (45e3,125e3,220e3,325e3):
        model=BusModel(np.array([p,390e3-p,net3])+storage,storage)
        responses=[model.nodal(h) for h in grid]
        freq.append([v[2] for v in responses])
        mu.append([v[1] for v in responses])
    np.savez_compressed(OUT/(prefix+"original_operating_sweeps.npz"),pa=xa/1000.,pb=xb/1000.,
        rms=rms,bidirectional_axis_kW=bidir/1000.,primary_rms_4q=primary,decay=decay,phase=phase,fixed_Pc_kW=net3/1000.,exchange_kW=x/1000.,
        modes=np.asarray(modes),exchange_rms=highest_current,exchange_margin=slack,
        swept_phase=phis[:,1],power_kW=power/1000.,frequency=grid,impedance=freq,
        return_minimum=mu,allocation_kW=np.array([45.,125.,220.,325.]))


def switch_transient(tag="M4",prefix=""):
    d=np.load(OUT/f"day_{tag}.npz")
    load=d["load"][168]*1000.
    battery=d["battery"][168]*1000.
    q=BusModel(load,battery)
    stages=[(0.,.04,np.zeros(6)),(.04,.14,np.r_[6000.,0,0,0,0,0]),
            (.14,.30,np.r_[0,4000.,-2200.,0,0,0])]
    z0=q.x.copy()
    initial=q.x.copy()
    initial[:3]+=[.85,-.42,.27]
    initial[6:9]+=[2.1,-1.2,.8]
    initial[3:6]+=[.0009,-.0004,.0003]
    def one(initial):
        old=initial.copy()
        tangent=initial-q.x
        clock=[]
        nonlinear=[]
        linear=[]
        for t0,t1,u in stages:
            t=np.linspace(t0,t1,int(round((t1-t0)*10000))+1)
            result=solve_ivp(lambda s,x:q.rhs(s,x,lambda t:u),(t0,t1),old,
                             method="DOP853",rtol=4e-10,atol=2e-11,t_eval=t,max_step=.00035)
            if not result.success:
                raise ArithmeticError(result.message)
            old=result.y[:,-1].copy()
            step=t[1]-t[0]
            augmented=np.zeros((13,13))
            augmented[:12,:12]=q.A
            augmented[:12,-1]=q.B@u
            prop=expm(step*augmented)
            ref=np.empty_like(result.y.T)
            ref[0]=q.x+tangent
            for i in range(1,len(t)):
                tangent=prop[:12,:12]@tangent+prop[:12,-1]
                ref[i]=q.x+tangent
            use=slice(None) if not clock else slice(1,None)
            clock.extend(t[use])
            nonlinear.extend(result.y.T[use])
            linear.extend(ref[use])
        return np.array(clock),np.array(nonlinear),np.array(linear)
    t,nl,lin=one(z0)
    tc,exc,lexc=one(initial)
    if not np.array_equal(t,tc) or np.any(np.diff(t)<=0):
        raise ArithmeticError("Initial-condition replay event clocks do not coincide.")
    np.savez_compressed(OUT/(prefix+"original_nonperiodic_replay.npz"),time=t,step=nl,linear_step=lin,
                       perturbed=exc,linear_perturbed=lexc,initial=initial,baseline=q.x,
                       command_changes=np.array([v[0] for v in stages]))


def matched_task_replay(tag="M4",prefix=""):
    from bus_integrator import advance_record
    d=np.load(OUT/f"day_{tag}.npz")
    with np.load(OUT/"templates_fast.npz") as templates:
        # Two actual held H100 template shapes placed on the two identical H100 banks.
        templates_=[templates["H1000"].copy(),templates["H1001"].copy(),templates["H1002"].copy()]
    h=np.arange(15000)
    base=d["load"][168].copy()
    storage=d["battery"][168].copy()
    arrivals=np.stack([x[(h+k)%len(x)] for x,k in zip(templates_,(0,1050,2850))],axis=1)
    arrivals-=arrivals.mean(axis=0)
    # Jobs have the same number of H100 servers, with identical 300 s residence.
    weight=np.array([6,6,6])
    scaled=arrivals*weight[None,:]/.955
    routes=[np.array([0,0,2]),np.array([0,2,2])]
    demand=[]
    vr=[]
    ripple=[]
    for route in routes:
        load=np.zeros((len(h),3))
        for j,dest in enumerate(route):load[:,dest]+=scaled[:,j]
        demand.append(load)
        model=BusModel(base*1000.,storage*1000.)
        loads=np.ascontiguousarray((base[None,:]+load)*1000.)
        state,al,_=advance_record(model.x.copy(),loads,model.s,model.phi,.02,8)
        vr.append(state[:,:3]-VDC)
        vv=state[:,:3]
        rms=np.empty((len(h),4))
        for i in range(len(h)):
            rms[i]=exact_cycle(np.r_[0.,al[i]]/(2*np.pi),np.r_[VDC,vv[i]])[1]
        ripple.append(rms)
    if np.max(abs(np.sum(demand[0],axis=1)-np.sum(demand[1],axis=1)))>1e-10:
        raise ArithmeticError("Integer job reassignment changed the aggregate power sequence.")
    f=np.geomspace(.4,75.,33)
    allocations=np.linspace(35e3,350e3,27)
    from sampled_ports import loss_factor
    basis=np.array([[1.,1.],[-1.,1.],[0.,-2.]])/np.sqrt([2.,6.])
    eta=[]
    for p in allocations:
        model=BusModel(np.array([p,390e3-p,(base[2]-storage[2])*1000.])+storage*1000.,storage*1000.)
        row=[]
        for hz in f:
            g=loss_factor(model,hz,R_WIND,orders=31)[:,:3]@basis
            val=np.linalg.svd(g,compute_uv=False)[0]**2
            row.append(val*1.e6)
        eta.append(row)
    phase=np.linspace(-np.pi,np.pi,121)
    freq=np.array([2.,5.,12.,30.])
    interaction=[]
    model=BusModel(base*1000.,storage*1000.)
    for hz in freq:
        g=loss_factor(model,hz,R_WIND,orders=63)
        z=3000.*np.stack([np.ones(len(phase)),np.exp(1j*phase),np.full(len(phase),.45j)])
        interaction.append(np.sum(abs(g[:,:3]@z)**2,axis=0))
    np.savez_compressed(OUT/(prefix+"matched_task_spectra.npz"),time=h*.02,dc_load=np.asarray(demand)+base,
                       ripple_V=vr,winding_rms_A=ripple,baseline_kW=base,storage_kW=storage,
                       allocated_templates=routes,server_counts=weight,frequency=f,allocation_kW=allocations/1000.,
                       zero_sum_W_per_kW2=eta,phase_rad=phase,interaction_Hz=freq,interaction_W=interaction)


if __name__=="__main__":
    with threadpool_limits(1):
        workpoint_sweep()
        switch_transient()
        matched_task_replay()
