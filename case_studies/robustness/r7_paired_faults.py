"""Replay the same 32 leakage, cooling and network draws through the fault window."""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import L,device,CELLS,R_WIND
from thermal import TAU,RTH,RSINK,TSINK
from isolation_physics import IsolatedTransformer,WindingState
from case_recovery_sections import EventBins
from r5_batch_bridge import phase_solution,intervals
from r7_paired_days import DatedExperiment,METHODS
from requalified_normal import CASES
from rack_transfer import rack_loads,decide_fault,TransferEquipment,local_trajectory
from checkpoints import normal
from fabric import DirectedTopology
from task_recovery import PortRecovery

SLOTS=np.array([48,96,144,168,216,252])
CURRENT_A=32.
JUNCTION_C=100.


class ThermalReplay:
    def __init__(self,factor):
        self.r=factor
        self.theta=np.zeros((4,len(TAU)))
        self.plate=0.
        self.temp=np.full(4,38.)

    def step(self,amps,dt,off=None):
        a=np.exp(-dt/(TAU*self.r)); b=np.exp(-dt/(TSINK*self.r))
        temp=self.temp.copy()
        for _ in range(30):
            chip=device(amps,temp)
            if off is not None:chip[off]=0.
            theta=a*self.theta+(1-a)*RTH*self.r*chip[:,None]
            plate=b*self.plate+(1-b)*4*RSINK*self.r*chip.sum()
            end=38.+theta.sum(1)+plate
            if np.max(abs(temp-end))<1e-9:break
            temp=end
        else:raise ArithmeticError("Thermal iteration failed")
        self.theta,self.plate,self.temp=theta,plate,end
        return float(end.max()),float(CELLS*np.sum(R_WIND*amps**2+4*chip))


def setup_plants(exp, methods=METHODS):
    plants={}
    for m in methods:
        tag=CASES[m]
        p,q,_,_,battery,en,_,temp,_=exp.fixed(m)
        if m in ("M3","M4"):
            guaranteed=np.sqrt(np.maximum(0.,(1250*.95)**2-p*p))
            q=np.clip(q,-guaranteed,guaranteed)
        rack,activity,members,day=rack_loads(tag)
        day=dict(day,battery=battery,energy=en,pg=p,q=q,Tj=temp.max(2))
        day["rms"]=intervals(phase_solution(day["load"]-day["battery"]))[-1]
        plants[m]=(rack,activity,members,day)
    return plants


def setup(exp):
    plants=setup_plants(exp)
    budget=pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9")
    keys=["mask_A","mask_B","mask_C"]
    unique=budget[["fault_slot",*keys]].drop_duplicates().set_index("fault_slot")
    if not unique.index.is_unique or set(unique.index)!=set(SLOTS):raise ArithmeticError("Noncausal rack selection")
    masks={k:tuple(map(int,v)) for k,v in unique[keys].iterrows()}
    return plants,masks


def draw_params(x):
    return SLOTS[int(x[0]*6)],int(x[1]*3),.88+.24*x[2:6],.78+.44*x[6],.60+.65*x[7]


def transfer_catalogs(plants,masks,output="r7_transfer_catalog_setup.csv"):
    equipment=TransferEquipment()
    catalogs={};clock=[]
    for method,plant in plants.items():
        book={};tic=perf_counter()
        for slot in sorted(masks):
            for port in range(3):
                for rack,power in enumerate(plant[0][slot,port]):
                    key=(equipment,port,float(power),(masks[slot][port] >> rack)&1,1.15)
                    if key not in book:
                        book[key]=local_trajectory(*key)[0]
        catalogs[method]=book
        clock.append(dict(method=method,circuits=len(book),offline_s=perf_counter()-tic))
    pd.DataFrame(clock).to_csv(OUT/output,index=False)
    return catalogs


class PowerEvents:
    """Integrate actual constant-load intervals between communications and rack events."""
    def __init__(self,slot):
        self.start=slot*300.
        self.times=[]
        self.commands=[]

    def interval(self,stage,begin,end,slot,healthy,transfer,extra,active,rates,missing,total):
        gross=np.where(healthy,stage.day["load"][slot]+transfer+extra,0.)
        storage=np.where(healthy,stage.day["battery"][slot],0.)
        action=np.r_[gross,storage]
        if abs(begin-self.start-(self.times[-1] if self.times else 0.))>2e-6:
            raise ArithmeticError("Gap in electrical event history")
        if self.commands and np.array_equal(action,self.commands[-1]):
            self.times[-1]=end-self.start
        else:
            self.commands.append(action)
            self.times.append(end-self.start)

    def replay(self,link,heat,fault):
        if abs(self.times[-1]-1800.)>1e-7:raise ArithmeticError("Truncated electrical mission")
        raw=[];bins=[];commands=np.array(self.commands)
        endtimes=np.array(self.times)
        boundaries=np.unique(np.r_[0.,endtimes,np.arange(15.,1800.1,15.)])
        points={};imax=0.;tmax=heat.temp.max()
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            j=np.searchsorted(endtimes,(a+b)/2)
            g=commands[j,:3];battery=commands[j,3:];net=tuple(g-battery)
            if net not in points:
                point=link.solve(np.array(net)*1000.)
                if abs(point.conservation_w)>1e-4:raise ArithmeticError("Isolated magnetic power balance")
                points[net]=point.rms_a
            amps=points[net]
            initial_hot=heat.temp.max();hot,_=heat.step(amps,b-a,fault+1)
            iw=float(max(amps));tw=float(max(initial_hot,hot))
            imax=max(imax,iw);tmax=max(tmax,tw)
            raw.append((a,b,*g,*battery,iw,initial_hot,hot))
            if b%15.==0.:
                bins.append((b,imax,tmax));imax=0.;tmax=hot
        if len(bins)!=120:raise ArithmeticError("Incomplete fault power bins")
        return bins,raw


def event(m,plant,mask,k,x,price,standby,reference_prefix=False,catalog=None,
          *,rack_budget=9,checkpoint_weights=None,bandwidth_policy=None,seat_order="deadline"):
    # All physical and communication inputs have identical units and the same draw for each method.
    slot,fault,leak,rh,bw=draw_params(x)
    mag=L[0,1];magnetic=mag*np.ones((4,4))+np.diag(leak*(L.diagonal()-mag))
    inverse=np.linalg.inv(magnetic);tag=CASES[m];day=plant[-1]
    # Preserve actual thermal history for this manufactured device before opening a winding.
    net=(day["load"]-day["battery"])[:slot+1]
    amps=intervals(phase_solution(net,inverse),inverse)[-1]
    heat=ThermalReplay(rh)
    for cur in amps[:slot]:heat.step(cur,300.)
    before_C=heat.temp.max()
    import copy
    normal_heat=copy.deepcopy(heat)
    _,slot_loss=normal_heat.step(amps[-1],300.)
    site=(net[-1].sum()+slot_loss/1000+standby)*price[slot]/12000.
    # The normal ledger also defines exactly the work promised at the original deadline.
    topology=DirectedTopology.cluster(uplink_gbps=200*bw,checkpoint_gbps=80*bw)
    history=normal(tag,save=False,topology=topology)
    begin=perf_counter()
    arm,route,held,_,_=decide_fault(m,slot,fault,plant,override=mask,ride_lookup=catalog)
    log=PowerEvents(slot)
    kwargs=dict(wiring=(route,held,plant[0]),link_scale=bw,controller=m,operating_day=day,
                checkpoint_reservation=checkpoint_weights if checkpoint_weights is not None else {},
                bandwidth_policy=bandwidth_policy)
    if checkpoint_weights is not None:
        from r6_zero_recovery import ReservedSeats
        kwargs["recovery_placement"]=ReservedSeats(seat_order)
    solver=PortRecovery(tag,fault,slot,6,history,recorder=log,resume_idle_prefix=True,**kwargs)
    e,_=solver.run()
    ms=1000*(perf_counter()-begin)
    if sum(bin(w).count("1") for w in arm)!=rack_budget:raise ArithmeticError("Common rack budget changed")
    if reference_prefix:
        bins=EventBins(slot)
        ref_arm,ref_route,ref_held,_,_=decide_fault(m,slot,fault,plant,override=mask)
        if tuple(ref_arm)!=tuple(arm) or tuple(ref_route)!=tuple(route) or held!=ref_held:
            raise ArithmeticError("Catalog changed switch transient or route")
        if checkpoint_weights is not None:
            kwargs["recovery_placement"]=ReservedSeats(seat_order)
        ref=PortRecovery(tag,fault,slot,6,history,recorder=bins,**kwargs).run()[0]
        for key in ("all_restored","final_debt_server_s","rollback_at_fault_server_s","last_durable_s",
                    "interrupted_service_server_s","healthy_due_shortfall_server_s","recovery_electricity_USD"):
            if not np.isclose(float(e[key]),float(ref[key]),rtol=1e-12,atol=2e-6):raise ArithmeticError(("Idle ledger replay",m,k,key))
    link=IsolatedTransformer(fault,WindingState.OPEN,inductance=magnetic)
    timebins,segments=log.replay(link,heat,fault)
    if reference_prefix:
        bins.finish()
        cumulative=np.zeros((120,6))
        for a,b,*fields in segments:
            cumulative[int((a+b)/30.)]+=np.array(fields[:6])*(b-a)/15.
        if not np.allclose(cumulative,np.c_[bins.gross,bins.storage],atol=1e-7,rtol=1e-10):
            raise ArithmeticError("Event power disagrees with the independent bin observer")
    vals=[(m,k,*t) for t in timebins]
    post_i=max(r[3] for r in vals);post_t=max(before_C,max(r[4] for r in vals))
    before_i=max(amps[slot-1])
    peak_i=max(post_i,before_i);peak_t=post_t
    return dict(group="failure",method=m,sample=k,slot=slot,failed_port=fault+1,
        leak_P=leak[0],leak_A=leak[1],leak_B=leak[2],leak_C=leak[3],thermal_factor=rh,bandwidth_factor=bw,
        mask_A=arm[0],mask_B=arm[1],mask_C=arm[2],peak_winding_A=peak_i,peak_junction_C=peak_t,
        before_winding_A=before_i,before_junction_C=before_C,post_winding_A=post_i,post_junction_C=post_t,
        safety_violation=bool(peak_i>CURRENT_A or peak_t>JUNCTION_C),
        restored=bool(e["all_restored"] and e["healthy_due_shortfall_server_s"]<=1e-6),
        debt_server_s=e["final_debt_server_s"],shortfall_server_s=e["interrupted_service_server_s"],
        healthy_shortfall_server_s=e["healthy_due_shortfall_server_s"],affected_jobs=e["affected_jobs"],
        native_jobs=e["native_jobs"],durable_jobs=e["durable_jobs"],migrated_GB=e["restored_payload_GB"],
        elapsed_ms=ms,cost_USD=site+e["recovery_electricity_USD"],normal_slot_USD=site,
        recovery_USD=e["recovery_electricity_USD"],elapsed_recovery_s=e["last_durable_s"],
        prefix_checked=reference_prefix),vals,[(m,k,*s) for s in segments]


def run():
    with threadpool_limits(1):
        exp=DatedExperiment();plants,masks=setup(exp)
        design=qmc.Sobol(8,scramble=True,seed=14323).random_base2(5)
        prior=pd.read_csv(OUT/"requalified_fault_device_fabric.csv")
        catalogs=transfer_catalogs(plants,masks)
        values=[];traces=[];segments=[]
        for k,x in enumerate(design):
            for m in METHODS[k%4:]+METHODS[:k%4]:
                row,trace,pieces=event(m,plants[m],masks[draw_params(x)[0]],k,x,exp.price,exp.standby,
                                reference_prefix=k in (0,15,31),catalog=catalogs[m])
                values.append(row);traces.extend(trace);segments.extend(pieces)
            if (k+1)%4==0: print("four methods observed on",k+1,"fault draws",flush=True)
        frame=pd.DataFrame(values).sort_values(["method","sample"])
        same=["slot","failed_port","leak_P","leak_A","leak_B","leak_C","thermal_factor","bandwidth_factor","mask_A","mask_B","mask_C"]
        if not np.allclose(frame[same],prior.sort_values(["method","sample"])[same],rtol=0,atol=1e-14):
            raise ArithmeticError("Changed previously enrolled fault inputs")
        frame.to_csv(OUT/"r7_paired_faults.csv",index=False)
        pd.DataFrame(traces,columns=["method","sample","sec","max_winding_A","max_junction_C"]).to_csv(OUT/"r7_fault_replay.csv",index=False)
        pd.DataFrame(segments,columns="method sample begin_s end_s gross_A_kW gross_B_kW gross_C_kW bank_A_kW bank_B_kW bank_C_kW winding_A start_C end_C".split()).to_csv(OUT/"r7_fault_events.csv",index=False)


if __name__=="__main__":
    run()
