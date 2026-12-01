"""Total derivative of the first positive-Q component at a fixed active-power slice.

Equal-energy historical B-port task-rate shifts perturb the two preceding windows.
Each perturbation rebuilds both heat memories, relocates the AC loss/feeder roots
and solves the storage participation inverse at the displaced boundary. The
analytical calculation differentiates the same branch and the same rainflow cycle.
"""
from pq_case_inputs import scheduled_day, POLICY, result as pq_file, reactive_commands
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from electrical import CELLS, R_WIND, VDC, FS, bridge_current
from inputs import OUT
from network import case33_cached, background
from operating_derivatives import magnetic_tangent, switch_loss_tangent, table_value_slope
from region_certificate import history, ThermalMemory
from sampled_ports import port_derivatives
from thermal import RTH, RSINK, TAU, TSINK
from thermal_event_history import timed_cycles
from pq_service_sections import (SLOT, STEPS, HOLD, GRID, BITS, RATING, PEAK_TEMP,
    WINDING_RATING, FrontMemory, front_history, BankThermalState, LocalAction,
    damage_index, Participation, TaskSpectrum, MissionWaves)

LIMIT = 1.e-5
STUDY_P = np.arange(175., 551., 7.5)


class RadialTangent:
    def __init__(self,node,multiplier):
        bus,tree=case33_cached
        self.index=node-1
        n=len(bus)
        self.path=np.zeros((n,len(tree)))
        for j,row in enumerate(tree):
            i,k=int(row[0])-1,int(row[1])-1
            self.path[k]=self.path[i]
            self.path[k,j]=1.
        self.impedance=(tree[:,2]+1j*tree[:,3])/(12.66**2/10.)
        self.zbus=(self.path*self.impedance) @ self.path.T
        self.base=multiplier*(bus[:,2]+1j*bus[:,3])/10000.
        self.eye=np.eye(n)

    def solve(self,p,q,derivatives=False):
        s=self.base.copy()
        s[self.index]+=(p-1j*q)/10000.
        volts=np.full(len(s),1.04+0.j)
        for k in range(60):
            currents=np.conj(s/volts)
            new=1.04-self.zbus@currents
            if np.max(abs(new-volts))<3.e-13:
                break
            volts=new
        else:
            raise ArithmeticError("AC root did not converge")
        branch=abs(self.path.T@currents)*10000./(np.sqrt(3.)*12.66)
        v=abs(volts[self.index])
        factor=1000./(np.sqrt(3.)*GRID.line_voltage)
        apparent=np.hypot(p,q)
        amps=factor*apparent/v
        margin=min((abs(volts).min()-.95)*1000.,(1.05-abs(volts).max())*1000.,300.-branch.max())
        if not derivatives:
            return amps,margin
        # dv - Z diag(conj(S/V^2)) conj(dv) = -Z diag(1/conj(V)) conj(dS)
        k=self.zbus*np.conj(s/volts**2)[None,:]
        real=np.block([[self.eye-k.real,-k.imag],[-k.imag,self.eye+k.real]])
        right=-self.zbus[:,self.index,None]/np.conj(volts[self.index])*np.array([1.,1j])[None,:]/10000.
        sol=np.linalg.solve(real,np.vstack((right.real,right.imag)))
        dv=sol[self.index]+1j*sol[len(volts)+self.index]
        dmag=(np.conj(volts[self.index])*dv).real/v
        slope=factor*np.array([p,q])/max(apparent,1.e-12)/v - amps*dmag/v
        return amps,margin,slope


def source_loss(i,t):
    resistance,dr=table_value_slope(t,np.array([25.,75.,125.,175.]),np.array([.008,.0098,.0124,.0157]))
    energy,de=table_value_slope(np.sqrt(2.)*i,np.array([0.,25.,75.,150.,225.,300.]),np.array([.52,1.02,2.02,3.37,5.06,6.95])*1.e-3)
    factor=GRID.carrier_hz*VDC/600.
    term=1.+.0011*(t-25.)
    return (.5*i*i*resistance+factor*energy*term,
            i*resistance+factor*de*np.sqrt(2.)*term,.5*i*i*dr+factor*energy*.0011)


@dataclass
class FrontDifferential:
    mem: FrontMemory
    dtheta: np.ndarray
    dplate: np.ndarray

    @classmethod
    def start(cls,mem,n=2):
        return cls(mem,np.zeros((3,n)),np.zeros(n))

    def step(self,amps,damps,dt):
        a=np.exp(-dt/TAU)
        b=np.exp(-dt/TSINK)
        store=self.mem.ambient+self.mem.poles@a+b*self.mem.sink
        gain=RTH@(1.-a)+4.*RSINK*(1.-b)
        t=self.mem.junction
        for _ in range(12):
            watts,si,st=source_loss(amps,t)
            res=t-store-gain*watts
            if abs(res)<5.e-12:break
            t-=res/(1.-gain*st)
        else:
            raise ArithmeticError("Front temperature tangent failed to close")
        dtj=(a@self.dtheta+b*self.dplate+gain*si*damps)/(1.-gain*st)
        dw=si*damps+st*dtj
        mem=FrontMemory(self.mem.poles*a+((1.-a)*RTH)*watts,
                        self.mem.sink*b+4.*RSINK*(1.-b)*watts)
        pole=a[:,None]*self.dtheta+((1.-a)*RTH)[:,None]*dw
        plate=b*self.dplate+4.*RSINK*(1.-b)*dw
        return FrontDifferential(mem,pole,plate),watts,dw,dtj


@dataclass
class WindingDifferential:
    mem: ThermalMemory
    pole: np.ndarray
    plate: float

    def step(self,load,dp,dt):
        field=magnetic_tangent(1000.*load)
        drms=field.rms_per_W @ (1000.*dp)
        a=np.exp(-dt/TAU)
        b=np.exp(-dt/TSINK)
        k=np.eye(4)*(RTH@(1.-a))+4.*RSINK*(1.-b)
        hold=self.mem.ambient+self.mem.theta@a+b*self.mem.sink
        t=hold.copy()
        for _ in range(14):
            watts,si,st=switch_loss_tangent(field.rms,t)
            jac=np.eye(4)-k*st
            res=t-hold-k@watts
            if np.max(abs(res))<8.e-12:break
            t-=np.linalg.solve(jac,res)
        else:
            raise ArithmeticError("Winding heat root failed to close")
        dtj=np.linalg.solve(jac,self.pole@a+self.plate*b+k@(si*drms))
        dw=si*drms+st*dtj
        m=ThermalMemory(self.mem.theta*a+((1.-a)*RTH)*watts[:,None],
                        b*self.mem.sink+4.*RSINK*(1.-b)*watts.sum(),self.mem.ambient)
        tangent=self.pole*a+((1.-a)*RTH)*dw[:,None]
        dp_plate=b*self.plate+4.*RSINK*(1.-b)*dw.sum()
        loss=CELLS*(4.*watts.sum()+R_WIND@field.rms**2)/1000.
        delta=CELLS*(4.*dw.sum()+2.*(R_WIND*field.rms)@drms)/1000.
        return WindingDifferential(m,tangent,dp_plate),load.sum()+loss,dp.sum()+delta


def initial_history(day,h):
    mult=background()
    t0=SLOT-2
    wind=history(day,t0)
    machine=WindingDifferential(wind,np.zeros_like(wind.theta),0.)
    front=FrontDifferential.start(front_history(day,t0))
    nominal_wind=machine
    nominal_front=front
    for t,direction in ((t0,-1.),(t0+1,1.)):
        # Same integrated B-port energy, same placement and service deadline at t0+2.
        net=day["load"][t]-day["battery"][t]
        slope=np.array([0.,direction,0.])
        machine,source,s_source=machine.step(net+h*slope,slope,300.)
        nominal_wind,base_source,_=nominal_wind.step(net,np.zeros(3),300.)
        radial=RadialTangent(int(day["node"]),mult[t])
        p0,q=day["pg"][t],day["q"][t]
        i0=radial.solve(p0,q)[0]
        nominal_front,w0,_,_=nominal_front.step(i0,np.zeros(2),300.)
        base_loss=4.*GRID.cells*w0+3.*GRID.series_resistance*i0**2
        p=p0
        for _ in range(15):
            i,slack,di=radial.solve(p,q,True)
            trial,w,der,_=front.step(i,np.array([0.,di[0]]),300.)
            front_loss=(4.*GRID.cells*w+3.*GRID.series_resistance*i*i-base_loss)/1000.
            term=p-p0-(source-base_source)-front_loss
            df=(4.*GRID.cells*der[1]+6.*GRID.series_resistance*i*di[0])/1000.
            if abs(term)<2.e-10:break
            p-=term/(1.-df)
        else:
            raise ArithmeticError("Historical P/Q/heat balance did not close")
        dpg=(s_source+4.*GRID.cells*der[0]/1000.)/(1.-df)
        front,_,_,_=front.step(i,np.array([di[0]*dpg,0.]),300.)
    return machine,front


def thermal_equality(front,current):
    state=front
    trace=[state.mem.junction]
    gradients=[state.dtheta.sum(0)+state.dplate]
    for duration in STEPS:
        state,_,_,g=state.step(current,np.array([0.,1.]),duration)
        trace.append(state.mem.junction)
        gradients.append(g)
    trace=np.asarray(trace)
    gradients=np.asarray(gradients)
    total=0.
    slope=np.zeros(2)
    for event in timed_cycles(trace):
        left,right=event.start.index,event.end.index
        width=event.range
        if width==0.:continue
        dr=np.sign(trace[right]-trace[left])*(gradients[right]-gradients[left])
        dm=.5*(gradients[right]+gradients[left])
        exponent=.35/8.617333262e-5/(event.center+273.15)**2
        slope+=event.loss*(4./width*dr+exponent*dm)
        total+=event.loss
    return total,slope


def lower_current(mem):
    grid=np.linspace(0.,GRID.rated_current,257)
    _,dam,_,_,_=mem.replay(grid,STEPS)
    feasible=np.flatnonzero(dam<=LIMIT)
    if not feasible.size or feasible[0]==0:
        raise ArithmeticError("The lower AC damage boundary is missing from this conditional experiment")
    j=feasible[0]
    def equality(amp):
        return mem.replay([amp],STEPS)[1][0]-LIMIT
    root=brentq(equality,grid[j-1],grid[j],xtol=2.e-12)
    return root


class PhysicalWitness:
    def __init__(self,day,wind,front,signal,limit=LIMIT):
        self.limit=limit
        self.wind=wind
        self.front=front
        self.path=Participation(day,SLOT)
        self.spectrum=signal
        self.feeder=RadialTangent(int(day["node"]),background()[SLOT])
        self.dc_cache={}
        self.intervals=[]
        for i,bits in enumerate(BITS):
            pmin=self.one(i,-1.)[0]
            pmax=self.one(i,1.)[0]
            self.intervals.append((pmin,pmax))

    def one(self,branch,u):
        key=(branch,float(u))
        if key in self.dc_cache:return self.dc_cache[key]
        cmd=self.path.setting(BITS[branch],u)
        field=LocalAction.calculate(self.path.load,cmd)
        state=BankThermalState.conditioned(self.wind,1,None)
        trace=[state.junction.copy()]
        peak=max(trace[0][0])
        energy=0.
        for dt in STEPS:
            end,t,w=state.advance(field.rms[None,:],dt)
            trace.append(end)
            peak=max(peak,t.max())
            energy+=dt*w.sum()
        watts=CELLS*(4.*energy/HOLD+R_WIND@(field.rms**2))/1000.
        value=field.net.sum()+watts,damage_index(np.stack(trace)).max(),peak,field,cmd
        self.dc_cache[key]=value
        return value

    def feasible(self,p,q):
        i,slack=self.feeder.solve(p,q)
        peak,dmg,loss,_,_=self.front.replay([i],STEPS)
        if min(slack,GRID.rated_current-i,RATING-np.hypot(p,q),PEAK_TEMP-peak[0])< -1.e-7 or dmg[0]>self.limit+1.e-12:
            return None
        request=p-loss[0]
        for j,(lo,hi) in enumerate(self.intervals):
            if not lo<=request<=hi or hi-lo<1.e-6:continue
            u=brentq(lambda x:self.one(j,x)[0]-request,-1.,1.,xtol=2.e-11)
            site,damage,thermal,field,cmd=self.one(j,u)
            if damage>self.limit+1.e-12 or thermal>PEAK_TEMP or np.any(field.rms>WINDING_RATING):continue
            if np.max(abs(field.phase))>.85 or np.max(abs(field.net))>450. or field.decay<6.:continue
            _,e0,e1,_=self.spectrum.limits(self.path.load,cmd,field)
            if any(self.feeder.solve(px,q)[1]<0 or self.feeder.solve(px,q)[0]>GRID.rated_current or np.hypot(px,q)>RATING for px in (p+e0,p+e1)):
                continue
            return j,u,abs(request-site),damage
        return None


def jacobian_validation(day):
    rows=[]
    for t in (SLOT-2,SLOT-1,SLOT):
        phi=day["phase"][t,1:]
        volts=np.full(3,VDC)
        _,angle,voltage=port_derivatives(phi,volts)
        for axis,base,step,jac in (("phase",phi,1.e-6,angle),("voltage",volts,.001,voltage)):
            for j in range(3):
                d=np.eye(3)[j]*step
                func=(lambda u:bridge_current(u,volts)) if axis=="phase" else (lambda u:bridge_current(phi,u))
                fd=(func(base+d)-func(base-d))/(2.*step)
                for k in range(3):
                    rows.append((t,axis,k,j,jac[k,j],fd[k],abs(jac[k,j]-fd[k])))
    pd.DataFrame(rows,columns=["slot","Jacobian","out","in","analytic","central","abs_error"]).to_csv(pq_file("pq_port_jacobians.csv"),index=False)


def run():
    day=scheduled_day()
    wave,_=MissionWaves(POLICY).slot(SLOT)
    signal=TaskSpectrum(wave[:int(HOLD/.02)])
    jacobian_validation(day)
    conditions={}
    checks=[]
    for h in (0.,.5,-.5,.25,-.25,.125,-.125):
        wind,front=initial_history(day,h)
        current=lower_current(front.mem)
        amount,ds=thermal_equality(front,current)
        if abs(amount-LIMIT)>2.e-12:raise ArithmeticError("Independent rainflow equality is inconsistent")
        obj=PhysicalWitness(day,wind.mem,front.mem,signal)
        conditions[h]=(obj,current,ds)
        checks.append((h,current,amount,ds[0],ds[1],front.mem.junction,wind.mem.theta.sum(),wind.mem.sink))
    if abs(conditions[0.][0].front.junction-front_history(day,SLOT).junction)>1.e-5:
        raise ArithmeticError("History experiment and P–Q plane start at different states")
    rows=[]
    for p in STUDY_P:
        roots={}
        evidence={}
        for h,(obj,critical,der) in conditions.items():
            def equality(q):
                return obj.feeder.solve(p,q)[0]-critical
            if equality(0.)>=0 or equality(RATING)<=0:break
            q=brentq(equality,0.,RATING,xtol=3.e-11)
            proof=obj.feasible(p,q)
            if proof is None:break
            # Distinct interior and exterior points are each checked by the
            # complete search. One PCC equality is a necessary condition for every branch.
            if h==0. and (obj.feasible(p,q+.1) is None or obj.feasible(p,q-.1) is not None):
                raise ArithmeticError("Root was not a local boundary of deliverable power")
            roots[h]=q
            evidence[h]=proof
        if len(roots)!=len(conditions):continue
        obj,ic,ds=conditions[0.]
        _,_,di=obj.feeder.solve(p,roots[0.],True)
        tangent=-ds[0]/(ds[1]*di[1])
        for step in (.5,.25,.125):
            fd=(roots[step]-roots[-step])/(2.*step)
            branch,u,res,dc_damage=evidence[0.]
            rows.append((p,roots[0.],step,roots[-step],roots[step],tangent,fd,abs(fd-tangent),branch,u,res,dc_damage))
    out=pd.DataFrame(rows,columns=["P_kW","Q_boundary_kvar","h_kW","minus_kvar","plus_kvar","analytic_kvar_per_kW",
        "resolved_kvar_per_kW","error_kvar_per_kW","witness_branch","witness_command","P_residual_kW","isolated_damage"])
    if len(out)<90 or out.error_kvar_per_kW.max()>1.e-4:raise ArithmeticError("Reoptimized directional derivative did not converge: "+str(out.describe()))
    out.to_csv(pq_file("pq_history_directions.csv"),index=False)
    pd.DataFrame(checks,columns=["shift_kW","critical_current_A","front_damage","partial_damage_history","partial_damage_current",
                                "front_junction_C","sum_magnetic_pole_K","magnetic_plate_K"]).to_csv(pq_file("pq_history_states.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
