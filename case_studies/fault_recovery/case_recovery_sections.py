"""Event-duration service/electrical accounting, open-terminal eigenmodes and inverse-domain sections."""
from itertools import product
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from recovery_geometry import ForwardOracle
from recovery import kernel,snapshot,EMAX,HOTMAX
from rack_transfer import decide_fault,rack_loads
from task_recovery import PortRecovery
from checkpoints import normal
from electrical import C,FS,CELLS,KI,KP,TAUL,TAUS,VDC,R_WIND,device
from isolation_physics import IsolatedTransformer,WindingState
from region_certificate import history
from thermal import TAU,RTH,TSINK,RSINK
from inputs import OUT
from case_flex_slices import TerminalSection,GridCapability,SourceHeat


class EventBins:
    def __init__(self,slot,minutes=30,width=15.):
        self.start=slot*300.
        self.width=width
        self.edges=np.arange(0.,minutes*60.+.5*width,width)
        self.elapsed=np.zeros(len(self.edges)-1)
        self.gross=np.zeros((len(self.elapsed),3))
        self.storage=self.gross.copy()
        self.compute=self.gross.copy()
        self.recovery=self.gross.copy()
        self.critical=self.elapsed.copy()
        self.reserve=self.gross.copy()

    def interval(self,stage,begin,end,slot,healthy,transfer,extra,active,rates,missing,total):
        rel=begin-self.start
        final=end-self.start
        native=np.zeros(3)
        for job in stage.tasks.values():
            if job.job.index not in stage.native_jobs:continue
            if not (job.job.start_slot<=slot<job.job.stop_slot):continue
            for seat in stage.seating[job.job.index]:
                rack=seat//6
                wire=stage.timings[rack]
                if wire is not None and wire.eligible and (wire.retained or rel>=wire.restart_s):
                    port=stage.route[rack]
                    if port>=0:native[port]+=1
        migrated=np.zeros(3)
        for task in active:migrated[task.port]+=rates[task.job.index]
        gross=np.where(healthy,stage.day["load"][slot]+transfer+extra,0.)
        battery=np.where(healthy,stage.day["battery"][slot],0.)
        while rel<final-1e-8:
            k=min(int((rel+1e-9)/self.width),len(self.elapsed)-1)
            horizon=min(final,self.edges[k+1])
            dt=horizon-rel
            if dt<=0:raise ArithmeticError("Fault event overlaps the end of its integration bins.")
            self.elapsed[k]+=dt
            self.gross[k]+=gross*dt
            self.storage[k]+=battery*dt
            self.compute[k]+=(native+migrated)*dt
            self.recovery[k]+=extra*dt
            self.critical[k]+=(total-missing)*dt
            self.reserve[k]+=np.where(healthy,stage.day["energy"][slot],0.)*dt
            rel=horizon

    def finish(self):
        if np.max(abs(self.elapsed-self.width))>2e-5:
            raise ArithmeticError("There is a hole in the postfault service/power time ledger.")
        for data in (self.gross,self.storage,self.compute,self.recovery,self.reserve):data/=self.elapsed[:,None]
        self.critical/=self.elapsed
        return self.edges[1:]


class OpenPortDynamics:
    def __init__(self,fault,initial,inductance=None):
        self.link=IsolatedTransformer(fault,WindingState.OPEN,inductance=inductance)
        self.fault=fault
        self.ok=np.flatnonzero(np.arange(3)!=fault)
        self.poles=initial.theta.copy()
        self.sink=initial.sink
        self.ambient=initial.ambient

    def linearization(self,gross,battery,point):
        ids=self.ok
        magnet=self.link
        volts=magnet.volts
        phi=point.phase_rad
        angle=phi[:,None]-phi
        weight=-magnet.cells*magnet.inverse/(2*np.pi*FS)
        np.fill_diagonal(weight,0.)
        terms=angle*(1-abs(angle)/np.pi)
        differential=weight*volts[None,:]*(1-2*abs(angle)/np.pi)
        J=(np.diag(differential.sum(axis=1))-differential)[np.ix_(ids+1,ids+1)]
        G=(weight*terms)[np.ix_(ids+1,ids+1)]
        ident=np.eye(2);zeros=np.zeros((2,2));ci=np.diag(1/C[ids])
        mat=np.block([[ci@(G-J@np.diag(KP[ids])),ci@J@np.diag(KI[ids]),-ci,ci],
                      [-ident,zeros,zeros,zeros],
                      [-np.diag(gross[ids]*1000./VDC**2/TAUL[ids]),zeros,-np.diag(1/TAUL[ids]),zeros],
                      [-np.diag(battery[ids]*1000./VDC**2/TAUS[ids]),zeros,zeros,-np.diag(1/TAUS[ids])]])
        residual=abs(magnet.demand(phi)-(gross[ids]-battery[ids])*1000.).max()
        if residual>1.e-3:raise ArithmeticError("Open-port equilibrium has a power mismatch.")
        return -np.linalg.eigvals(mat).real.max()

    def advance(self,gross,battery,dt):
        net=gross-battery
        if abs(net[self.fault])>1e-8:raise ArithmeticError("Disconnected battery is still being used.")
        point=self.link.solve(net*1000.)
        alpha=self.linearization(gross,battery,point)
        next_t=self.advance_temperature(point.rms_a,dt)
        return point.rms_a,next_t,alpha

    def advance_temperature(self,rms,dt):
        a=np.exp(-dt/TAU);b=np.exp(-dt/TSINK)
        T=self.ambient+self.poles.sum(axis=1)+self.sink
        for _ in range(30):
            w=device(rms,T)
            w[self.fault+1]=0.
            next_poles=a*self.poles+(1-a)*RTH*w[:,None]
            next_sink=b*self.sink+(1-b)*4.*RSINK*w.sum()
            next_t=self.ambient+next_poles.sum(axis=1)+next_sink
            if abs(next_t-T).max()<1.e-10:break
            T=next_t
        else:raise ArithmeticError("Post-isolation electrothermal endpoint did not converge.")
        self.poles=next_poles
        self.sink=next_sink
        return next_t


def metered_faults():
    base=pd.read_csv(OUT/"dual_feed_cases.csv").set_index(["method","fault_slot","failed_port"])
    selected=(48,96,144,168,216,252)
    records=[];rows=[]
    for method in ("M1","M2","M3","M4"):
        foundation=rack_loads(method)
        cohort=normal(method,save=False)
        day=foundation[3]
        for slot,failed in product(selected,range(3)):
            arm,route,held,risk,emergency=decide_fault(method,slot,failed,foundation)
            meter=EventBins(slot,width=15.)
            session=PortRecovery(method,failed,slot,6,cohort,wiring=(route,held,foundation[0]),recorder=meter)
            metrics,samples=session.run()
            ref=base.loc[(method,slot,failed+1)]
            if bool(metrics["all_restored"])!=bool(ref.all_restored) or abs(metrics["final_debt_server_s"]-ref.final_debt_server_s)>.01:
                raise ArithmeticError("Observation changed the task recovery decisions.")
            clock=meter.finish()
            dynamics=OpenPortDynamics(failed,history(day,slot))
            min_alpha=np.inf;max_T=-np.inf;peak_current=0.
            for i,sec in enumerate(clock):
                rms,tj,decay=dynamics.advance(meter.gross[i],meter.storage[i],meter.width)
                util=(meter.gross[i]-meter.storage[i])/450.
                min_alpha=min(min_alpha,decay)
                max_T=max(max_T,max(tj))
                peak_current=max(peak_current,max(rms))
                if slot==168:
                    records.append([method,failed+1,sec,*meter.gross[i],*meter.storage[i],*meter.compute[i],
                                    *meter.reserve[i],*util,decay,*tj,*rms,meter.critical[i]])
            rows.append((method,slot,failed+1,min_alpha,max_T,peak_current))
    col=["method","failed_port","time_s"]
    for var in ("gross_kW","battery_kW","work_rate","reserve_kWh","utilization"):
        col.extend(var+"_"+p for p in "ABC")
    col+=["decay_s"]+["T_C_"+p for p in "PABC"]+["rms_A_"+p for p in "PABC"]+["critical_service"]
    pd.DataFrame(records,columns=col).to_csv(OUT/"fault_event_meter.csv",index=False)
    pd.DataFrame(rows,columns=["method","slot","failed_port","minimum_decay_s","peak_junction_C","peak_rms_A"]).to_csv(OUT/"open_fault_metrics.csv",index=False)


def witness_table():
    # Specific integer states chosen by position relative to their own boundaries,
    # before reading the forward solver. A negative frontier denotes an empty section.
    selections=[("Interior A",1,8,9,1,-3),("Interior B",2,6,7,2,-2),("Boundary C",3,7,6,2,0),
                ("Exterior A",1,5,5,2,1),("Hot state B",2,5,8,4,0),("Low storage C",3,5,1,2,1)]
    rows=[]
    for label,port,cap,e,hot,delta in selections:
        k=kernel(cap,6)[0,e,hot,0]
        if k<0:raise ValueError("Witness baseline has no feasible grid point.")
        debt=int(k+delta)
        forward=ForwardOracle(cap)
        independent=forward.feasible(e,hot,0,debt,6)
        completion=next((5*h for h in range(1,7) if forward.feasible(e,hot,0,debt,h)),np.nan)
        if (debt<=k)!=independent:raise ArithmeticError("Witness and inverse reachability disagree.")
        rows.append((label,port,cap,e*1.5,hot,debt,k,debt<=k,independent,completion))
    pd.DataFrame(rows,columns=["state","failed_port","capacity","energy_kWh","heat_class","debt","boundary","inverse","forward","firm_minutes"]).to_csv(OUT/"explicit_recovery_witnesses.csv",index=False)


def inverse_sections():
    day=dict(np.load(OUT/"day_M4.npz"))
    inp=np.load(OUT/"day_input.npz")["inference"]
    from dispatch import base
    jobs,ex,idle,active=base()
    t=168
    energy=day["energy"][t];temperature=day["Tj"][t,1:]
    inputs=np.arange(0,25)
    temps=np.arange(40.,65.,.5)
    g=np.zeros((len(temps),len(inputs)),dtype=int)
    feasible=g.copy()
    backup=day["seats"][t].copy()
    for j,temp in enumerate(temps):
        for i,used in enumerate(inputs):
            nodes=backup.copy();nodes[0]=used
            cap,e,hot,debt=snapshot(1,nodes,energy,np.full(3,temp),day["pending"][t,1],inp[t])
            floor=kernel(cap)[0,e,hot,0]
            g[j,i]=floor-debt
            feasible[j,i]=debt<=floor
    np.savez_compressed(OUT/"heat_load_recovery.npz",temperature=temps,seats=inputs,
                        design_port_kW=idle[0]*24+12.+inputs*active[0],margin=g,feasible=feasible)
    # Build a finite dispatch slice. Each variable server count is an integer.
    # The two healthy battery reservoirs inherit their energy from the same previous slot.
    model=GridCapability()
    src=SourceHeat.from_temperature(54.)
    mem=history(day,t)
    rr=[]
    for na,nb in product(range(int(inp[t,0]),25,2),range(int(inp[t,1]),25,2)):
        seats=backup.copy();seats[:2]=[na,nb]
        gross=day["load"][t]+(seats-backup)*active
        for step in (-75.,-37.5,0.,37.5,75.):
            bat=day["battery"][t].copy()
            bat=np.clip(bat+step,-100.,100.)
            E=day["energy"][t-1]-np.where(bat>=0,bat/np.sqrt(.85),bat*np.sqrt(.85))/12.
            if min(E)<28-1e-8 or max(E)>178.+1e-8:continue
            cap=TerminalSection.make(gross-bat,bat,mem)
            if not cap.thermal_ok():continue
            qlim,igrid,loss=model.apparent_current(cap,src,model.maximum)
            ds=[]
            for p in range(3):
                c,e,h,debt=snapshot(p,seats,E,cap.junction[1:],day["pending"][t,p],inp[t])
                ds.append(kernel(c)[0,e,h,0]-debt)
            rr.append((na,nb,step,igrid,qlim,min(ds),*ds))
    pd.DataFrame(rr,columns=["A_servers","B_servers","battery_offset_kW","grid_kW","Qmax_kvar","minimum_debt_guard","guard_A","guard_B","guard_C"]).to_csv(OUT/"normal_inverse_pq_points.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        witness_table()
        inverse_sections()
        metered_faults()
