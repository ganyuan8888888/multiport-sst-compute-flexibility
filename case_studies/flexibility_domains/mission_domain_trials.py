"""Independent mission slices for phase transfer, inverse-domain observations and post-outage accounting."""
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import CELLS,FS,VDC,terminal,exact_cycle,flow_phi
from recovery import snapshot,kernel
from task_recovery import PortRecovery
from rack_transfer import rack_loads,decide_fault
from checkpoints import normal
from case_recovery_sections import EventBins,OpenPortDynamics
from region_certificate import history,external_state
from support_certification import PointReplay
from mission_waves import MissionWaves

def daily_transfers(policies=None,filename="mission_phase_redistribution.npz"):
    group={}
    if policies is None:policies={m:m for m in ("M1","M2","M3","M4")}
    for m,tag in policies.items():
        d=np.load(OUT/("day_"+tag+".npz"))
        angles=d["phase"];net=d["load"]-d["battery"]
        transfer=np.array([terminal(p)*CELLS/1000. for p in angles])
        if np.max(abs(-transfer[:,1:]-net))>1e-5:raise ArithmeticError("Mission power transfer mismatch.")
        group[m+"_power"]=transfer;group[m+"_phase"]=angles
    d=np.load(OUT/("day_"+policies["M4"]+".npz"));net=d["load"]-d["battery"]
    shares=np.linspace(0.,1.,61);rows=np.zeros((len(shares),288));phase=np.zeros((len(shares),288,3))
    for t,work in enumerate(net):
        last=None
        for i,u in enumerate(shares):
            combined=work[0]+work[1]
            target=np.array([u*combined,(1-u)*combined,work[2]])*1000.
            lag=flow_phi(target,start=last);last=lag[1:]
            p,r=exact_cycle(lag/(2*np.pi),np.full(4,VDC))
            if abs(CELLS*p[1:]+target).max()>.002:raise ArithmeticError("A mission surface point violates transfer balance.")
            rows[i,t]=r[2];phase[i,t]=lag[1:]
    np.savez_compressed(OUT/filename,hours=np.arange(288)/12.,
                        share=shares,rms_B=rows,section_phase=phase,**group)

def domain_density(policies=None,prefix=""):
    from rack_transfer import prefault_resources
    inf=np.load(OUT/"day_input.npz")["inference"]
    n=288
    offsets=[-5.,-2.5,0.,2.5,5.]
    tracks=[]
    for m,tag in (policies or {k:k for k in ("M1","M2","M3","M4")}).items():
        d=np.load(OUT/("day_"+tag+".npz"))
        for t in range(n):
            energy,temp=prefault_resources(d,t) if policies is not None else (d["energy"][t],d["Tj"][t])
            for p in range(3):
                for dt in offsets:
                    cap,e,h,work=snapshot(p,d["seats"][t],energy,temp[1:]+dt,d["pending"][t,p],inf[t])
                    maxdebt=max(-1,kernel(cap)[0,e,h,0])
                    tracks.append((m,t,p+1,dt,cap,e,h,work,maxdebt,d["load"][t,p]))
    g=pd.DataFrame(tracks,columns=["method","slot","port","heat_shift_K","capacity","energy_units","heat",
                                   "required_debt","max_debt","load_kW"])
    g.to_csv(OUT/(prefix+"daily_recovery_samples.csv"),index=False)
    debt=np.arange(-1,69)
    raw=np.zeros((len(debt),n))
    for c in g.itertuples():
        if c.max_debt>debt[-1]:raise ArithmeticError("Recovery ordinate exceeds analysis grid.")
        raw[int(c.max_debt)+1,c.slot]+=1
    raw/=raw.sum(axis=0)
    # Declared display kernel: one server-slot in debt, two five-minute intervals in time.
    # Discrete empirical counts are saved alongside the displayed estimate.
    mass=gaussian_filter1d(gaussian_filter1d(raw,1.,axis=0,mode="constant"),2.,axis=1,mode="nearest")
    mass/=mass.sum(axis=0)
    np.savez_compressed(OUT/(prefix+"daily_recovery_density.npz"),hours=np.arange(n)/12.,debt=debt,raw=raw,mass=mass)

def boundary_loads():
    data=pd.read_csv(OUT/"expanded_reference_points.csv").query("depth==13").copy()
    state=external_state("M4",168,False);oracle=PointReplay(state)
    result=[]
    for z in data.itertuples():
        trip,limit,current,temperature=oracle.quantities(z.P_A_kW*1000.,z.P_B_kW*1000.)
        apparent_limit=1250.*state.voltage_floor
        pac=np.sqrt(max(0.,apparent_limit**2-(limit/1000.)**2))
        apparent=np.hypot(pac,z.Q_kvar)
        if bool(z.reference)!=bool(np.min(trip)>=0 and abs(z.Q_kvar)<=limit/1000.):
            raise ArithmeticError("Reference sample classification changed on independent replay.")
        result.append((z.sample,pac,z.Q_kvar,apparent,apparent_limit-apparent,max(current),max(temperature),z.certified,z.reference))
    pd.DataFrame(result,columns=["sample","grid_guard_kW","Q_kvar","S_kVA","S_guard_kVA","winding_A","temperature_C",
                                 "certified","reference"]).to_csv(OUT/"pressure_physical_coordinates.csv",index=False)

class ServiceMeter(EventBins):
    def __init__(self,slot):
        super().__init__(slot,width=15.)
        self.executed=np.zeros((len(self.elapsed),3))
        self.in_flight=np.zeros(len(self.elapsed))
        self.durable=np.zeros(len(self.elapsed))
        self.due=np.zeros(len(self.elapsed))

    def interval(self,stage,begin,end,slot,healthy,transfer,extra,active,rates,missing,total):
        super().interval(stage,begin,end,slot,healthy,transfer,extra,active,rates,missing,total)
        start=begin-self.start;finish=end-self.start
        prev_saved=sum(max(0.,min(x.target,x.saved)-x.initial_saved) for x in stage.tasks.values()) if all(hasattr(x,"initial_saved") for x in stage.tasks.values()) else stage.initial_debt-sum(max(0,x.target-x.saved) for x in stage.tasks.values())
        native=0.;native_saved=0.;inflight=0.
        for item in stage.tasks.values():
            if item.job.index in stage.native_jobs:
                live=min(item.target,item.job.planned_work(begin))
                inflight+=max(0.,live-item.saved)
            else:inflight+=max(0.,min(item.work,item.target)-item.saved)
        while start<finish-1e-8:
            index=min(int((start+1e-9)/self.width),len(self.elapsed)-1)
            edge=min(finish,self.edges[index+1]);duration=edge-start
            for item in active:self.executed[index,item.port]+=rates[item.job.index]*duration
            self.in_flight[index]+=inflight*duration
            self.durable[index]+=prev_saved*duration
            self.due[index]+=stage.initial_debt*duration
            start=edge

def fault_missions(methods=("M1","M2","M3","M4"),filename="paired_recovery_missions.csv",policy=None,rack_masks=None,bank_policy=None,checkpoint_plan=None,placement_factory=None,decision_view=None,port_work=None):
    import json,hashlib
    target=OUT/filename
    lock=OUT.parent/"review"/"approved_panels.json"
    if filename=="paired_recovery_missions.csv" and lock.is_file() and target.is_file():
        chosen=json.loads(lock.read_text(encoding="utf8")).get("R11b",{})
        if chosen.get("results/paired_recovery_missions.csv")==hashlib.sha256(target.read_bytes()).hexdigest():
            return
    rows=[];terminal=[]
    for m in methods:
        base=rack_loads(m);cohort=normal(m,save=False);day=base[3]
        planning=base if decision_view is None else decision_view(base)
        source=MissionWaves(m)
        slots=(48,96,144,168,216,252)
        reservations={(s,p):checkpoint_plan(cohort,s,p) for s in slots for p in range(3)} if checkpoint_plan is not None else {}
        for slot in slots:
            measured=[]
            for k in range(slot,slot+6):
                wave,_=source.slot(k)
                measured.extend(wave.reshape(20,-1,3).mean(1)/1000.-day["load"][k])
            measured=np.array(measured)
            for p in range(3):
                name=policy or ("M4" if m.startswith("M4") else m)
                fixed={} if rack_masks is None else {"override":rack_masks[slot]}
                arm,route,held,_,_=decide_fault(name,slot,p,planning,**fixed)
                recorder=ServiceMeter(slot)
                post_day=day if bank_policy is None else bank_policy(day,base[0],p,slot,route,held)
                service_day=post_day if decision_view is None else decision_view((*base[:3],post_day))[3]
                worker=PortRecovery(m,p,slot,6,cohort,wiring=(route,held,base[0]),recorder=recorder,operating_day=service_day,controller=name if name in ("M1","M2") else m,
                                    checkpoint_reservation=reservations.get((slot,p)),
                                    recovery_placement=placement_factory() if placement_factory else None)
                metrics,trace=worker.run();sec=recorder.finish()
                if port_work is not None:
                    if np.any(abs(recorder.compute[:,p])>1e-7):
                        raise ArithmeticError("Service recorded on the isolated port")
                    port_work.extend((name,slot,p+1,t,*recorder.compute[j]) for j,t in enumerate(sec))
                terminal.append(dict(**metrics,armed_racks=sum(bin(int(mask)).count("1") for mask in arm),
                                     recovery_bank_status=post_day.get("recovery_bank_status","issued"),
                                     recovery_bank_residual=post_day.get("recovery_bank_residual",0.)))
                thermal=OpenPortDynamics(p,history(day,slot));healthy=np.arange(3)!=p
                energy=day["energy"][slot-1].copy();energy[p]=0.
                for j,t in enumerate(sec):
                    tt=slot+j//20
                    load=recorder.gross[j].copy()
                    load[healthy]+=measured[j,healthy]
                    # When a physical rack transfers, distribute the measured failed-port ripple
                    # in proportion to actual nominal loads of its energized rack branches.
                    rack_kw=base[0][tt,p];total=rack_kw.sum()
                    alive=0.
                    for rack,q in enumerate(route):
                        if q>=0 and held[rack] is not None and held[rack].eligible and t>=held[rack].connect_s and total>0:
                            load[q]+=measured[j,p]*rack_kw[rack]/total
                    bat=recorder.storage[j].copy()
                    # Power & state here describe the commanded, healthy battery. Continue each physical
                    # reservoir from its pre-fault state; integration is independent from the normal day.
                    new_energy=energy-np.where(bat>=0.,bat/np.sqrt(.85),bat*np.sqrt(.85))*15/3600.
                    if np.any(new_energy[healthy]<-1e-6) or np.any(new_energy>200.00001):
                        raise ArithmeticError("A surviving battery left its physical range.")
                    energy=new_energy
                    rms,tj,alpha=thermal.advance(load,bat,15.)
                    native=(day["seats"][tt]-source.day["seats"][tt]*0)-worker.workload["inference"][tt]
                    computing=recorder.compute[j].sum()+native[healthy].sum()
                    rows.append((m,slot,p+1,t,*load,*energy,*((load-bat)/450),*tj,
                       computing+recorder.critical[j],recorder.in_flight[j]/15.,recorder.durable[j]/15.,recorder.due[j]/15.,
                       recorder.executed[j].sum()/15.,alpha))
    cols=["method","slot","port","sec"]+[a+"_"+c for a in ("load","energy","util") for c in "ABC"]
    cols+=["T_"+c for c in "PABC"]+["effective_rate","in_flight","confirmed","target","migrated_rate","decay_s"]
    pd.DataFrame(rows,columns=cols).to_csv(target,index=False)
    return pd.DataFrame(terminal)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        for step in sys.argv[1:]:{"phase":daily_transfers,"density":domain_density,"classification":boundary_loads,"fault":fault_missions}[step]()
