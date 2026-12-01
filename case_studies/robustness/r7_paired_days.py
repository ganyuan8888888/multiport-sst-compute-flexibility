"""Reissue dated decisions under the original 30-day R7 forecast and settlement protocol."""
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT, DT
from dispatch import base,assignment,energy_dispatch
from electrical import VDC
from requalified_normal import CASES
from rack_transfer import TransferEquipment
from commutation_losses import Curves
from r5_batch_bridge import dc_losses,phase_solution,intervals
from historical_daily_optimization import task_state,grid_control,boundary_balance
from literature_risk_control import solve_risk_reserve
from preventive_voltage_response import derive_floors
from mission_operating_atlas import background_records,complex_radial
from network import background
from sampled_ports import state_matrices

METHODS=("M1","M2","M3","M4")
DATE_TAG={"M1":"M1","M2":"M2","M3":"M3","M4":"M4ramp14"}
COST_TOLERANCE=.05
TIME_TOLERANCE=.05
DEST=OUT/"r7_issued_days"


def project(p,request,bp,bq,node,solver=complex_radial):
    q=request.copy()
    for _ in range(40):
        v,amps,_=solver(bq,bp,p,q,node)
        cap=np.sqrt(np.maximum(0.,(1250*v[:,node-1])**2-p*p))
        nex=np.clip(request,-cap,cap)
        if np.max(abs(nex-q))<1e-8:break
        q=nex
    else: raise ArithmeticError("Conditional AC projection did not converge")
    if np.max(np.hypot(p,q)-1250*v[:,node-1])>1e-6:raise ArithmeticError("Infeasible AFE action")
    return q,v,amps


class DatedExperiment:
    def __init__(self,compiled=False):
        self.compiled=compiled
        self.templates={}
        self.solver=complex_radial
        if compiled:
            from r7_online_models import radial
            self.solver=radial
        self.inputs=base()
        self.curves=Curves()
        self.price=self.inputs[1]["price"]
        self.ramps=np.load(OUT/"reference_M1_training_scenarios.npz")["ramps"]
        self.requests=pd.read_csv(OUT/"requalified_normal_slots.csv")
        self.standby=9*TransferEquipment().armed_standby_w/1000.
        old=np.load(OUT/"day_M4ramp14.npz")
        self.ramp=float(np.max(abs(np.diff((old["load"]-old["battery"]).sum(1)))))
        # Initialize the shared compiled evaluator, and charge no first method for JIT.
        dc_losses((old["load"]-old["battery"])[:1],self.curves)
        if compiled:
            trial=np.array([1.])
            radial(trial,trial,trial,trial,int(old["node"]))

    def prepare(self):
        from r7_online_models import JobTemplate,RecoveryFloors
        rows=[]
        tic=perf_counter()
        self.floor_atlas=RecoveryFloors()
        self.floor_seconds=perf_counter()-tic
        for m in METHODS:
            p=np.load(OUT/f"assign_{DATE_TAG[m]}.npz")["plan"]
            for ix in range(10):
                tic=perf_counter()
                model=JobTemplate(m,p,set(np.flatnonzero(np.arange(len(p))%10==ix)),self.inputs)
                self.templates[m,ix]=model
                rows.append((m,ix,len(model.base),int(model.keep.sum()),perf_counter()-tic))
        setup=pd.DataFrame(rows,columns="method release_class full_variables online_variables offline_s".split())
        setup["predecessor_atlas_s"]=0.
        setup.loc[(setup.method=="M4")&(setup.release_class==0),"predecessor_atlas_s"]=self.floor_seconds
        setup.to_csv(OUT/"r7_template_setup.csv",index=False)

    def bank(self,m,day,price,economic,online=False):
        limits=goal=floors=None
        if m=="M1":
            risk=solve_risk_reserve(day,self.ramps,price)
            limits=100.-np.repeat(risk.reserve_kW.to_numpy(),3)/3.
            goal=np.repeat((risk.discharge_kW-risk.charge_kW).to_numpy(),3)
        if m=="M4":
            lookup=self.floor_atlas.evaluate if self.compiled and online else derive_floors
            floors,_=lookup(day,self.inputs[1]["inference"])
        ramp=self.ramp if economic and m in ("M3","M4") else None
        return energy_dispatch(day["load"],price,m,limits,floors,goal,ramp_envelope_kw=ramp,
                               merge_floor_rows=self.compiled and online)

    def meter(self,day,bat):
        net=day["load"]-bat
        loss,temp=dc_losses(net,self.curves)
        return net.sum(1)+loss+self.standby,temp

    def economic(self,grid,price,service,bat):
        energy=DT*np.dot(grid,price)/1000
        bank=.012*DT*np.abs(bat).sum()
        return float(energy+service+bank),float(energy),float(bank)

    def fixed(self,m):
        tag=CASES[m];issued=dict(np.load(OUT/f"day_{tag}.npz"))
        plan=np.load(OUT/f"assign_{tag}.npz")["plan"]
        day,service=task_state(plan,self.inputs)
        if not np.allclose(day["load"],issued["load"],rtol=0,atol=1e-7):
            raise ArithmeticError(f"Fixed load changed for {m}")
        bat,en=issued["battery"],issued["energy"]
        oldp,t=self.meter(day,bat)
        original=self.economic(oldp,self.price,service,bat)[0]
        request=self.requests[self.requests.method==m].sort_values("slot").reactive_kvar.to_numpy()
        p=oldp
        if m in ("M3","M4"):
            # Common cash objective at the declared design-day slew; M4 adds its predecessor.
            # Choose using only the design tariff. Keep feasible issued controls available.
            b,e=self.bank(m,day,self.price,True)
            pnew,tnew=self.meter(day,b)
            if self.economic(pnew,self.price,service,b)[0]<=original:
                bat,en,p,t=b,e,pnew,tnew
                bp=background()
                request,_,_=grid_control(p,bp,bp,int(issued["node"]),self.solver)
        if self.compiled and m in ("M3","M4"):
            guaranteed=np.sqrt(np.maximum(0.,(1250*.95)**2-p*p))
            request=np.clip(request,-guaranteed,guaranteed)
        return p,request,int(issued["node"]),service,bat,en,day,t,original

    def full(self,j,date,bp,bq,m,price):
        tag=DATE_TAG[m]
        plan0=np.load(OUT/f"assign_{tag}.npz")["plan"]
        node=int(np.load(OUT/f"day_{tag}.npz")["node"])
        ix=np.arange(len(plan0))%10==j%10
        dest=DEST/(date+"_"+m);dest.mkdir(exist_ok=True,parents=True)
        tic=perf_counter()
        if self.compiled:
            template=self.templates[m,j%10]
            plan=template.solve(price)
        else:
            plan=assignment(m,output_file=dest/"jobs.npz",budget_s=24.,starting_plan=plan0,
                            price_override=price,movable_jobs=set(np.flatnonzero(ix)))
        if ix.sum()!=39 or not np.array_equal(plan[~ix],plan0[~ix]):raise ArithmeticError("Changed existing commitments")
        day,service=task_state(plan,self.inputs);placement=perf_counter()
        bat,en=self.bank(m,day,price,True,online=True);bank=perf_counter()
        p,temp=self.meter(day,bat);physical=perf_counter()
        q,v,amps=grid_control(p,bp,bq,node,self.solver);end=perf_counter()
        cash,energy,throughput=self.economic(p,price,service,bat)
        detail=self.check_internal(day,bat,en,temp,m)
        if self.compiled:
            vr,ir,_=complex_radial(bq,bp,p,q,node)
            if np.max(abs(vr-v))>2e-9 or np.max(abs(ir-amps))>2e-6:raise ArithmeticError("Independent voltage/current replay mismatch")
            if m=="M4":
                original=derive_floors(day,self.inputs[1]["inference"])
                fast=self.floor_atlas.evaluate(day,self.inputs[1]["inference"])
                if not all(np.array_equal(x,y) for x,y in zip(original,fast)):
                    raise ArithmeticError("A cached predecessor differs from an original full kernel evaluation")
                previous=np.vstack((np.full((1,3),100.),en[:-1]))
                if any(((e.sum(axis=1,keepdims=True)-e)<original[0]-1e-6).any() for e in (previous,en)):
                    raise ArithmeticError("An original survivor-energy constraint was violated")
        np.savez_compressed(dest/"decision.npz",plan=plan,battery=bat,energy=en,site_kW=p,
                            reactive_kvar=q,price=price,voltage=v,branch_A=amps,junction_C=temp)
        return dict(date=date,method=m,group="reoptimized",cost_USD=cash,energy_USD=energy,
                    service_USD=service,throughput_USD=throughput,elapsed_ms=1000*(end-tic),
                    placement_s=placement-tic,storage_s=bank-placement,thermal_s=physical-bank,grid_s=end-physical,
                    solve_gap=template.gap if self.compiled else float(np.load(dest/"jobs.npz")["solver_gap"]),
                    **feeder(v,amps),**detail)

    def check_internal(self,day,bat,en,temp,m):
        net=day["load"]-bat
        phi=phase_solution(net);rms=intervals(phi)[-1]
        alpha=min(-np.linalg.eigvals(state_matrices(1000*load,1000*b,ph[1:],np.full(3,VDC))[0]).real.max()
                  for load,b,ph in zip(day["load"],bat,phi))
        if np.max(abs(en[-1]-100.))>1e-5 or np.max(abs(100.+np.cumsum(np.where(bat>=0,-bat/np.sqrt(.85),-bat*np.sqrt(.85))*DT,axis=0)-en))>1e-5:
            raise ArithmeticError("Bank energy residue")
        slack=boundary_balance(day["seats"],day["pending"],self.inputs[1]["inference"],en,temp.max(2))
        if m=="M4" and slack<0: raise ArithmeticError("M4 predecessor no longer feasible")
        return dict(peak_winding_A=rms.max(),peak_junction_C=temp.max(),min_decay_s=alpha,
                    min_predecessor=slack,max_port_kW=np.max(abs(net)))


def feeder(v,amps):
    bad=((v[:,1:]<.95)|(v[:,1:]>1.05)).any(axis=1)
    ibad=(amps>300.).any(axis=1)
    return dict(safety_violation=bool((bad|ibad).any()),voltage_bad_min=5*bad.sum(),current_bad_min=5*ibad.sum(),
                v_min=v[:,1:].min(),v_max=v[:,1:].max(),branch_max_A=amps.max())


def run(compiled=True):
    with threadpool_limits(1):
        exp=DatedExperiment(compiled)
        if compiled:exp.prepare()
        fixed={m:exp.fixed(m) for m in METHODS}
        detail={m:exp.check_internal(d[6],d[4],d[5],d[7],m) for m,d in fixed.items()}
        calibration=[]
        for m,d in fixed.items():
            cost=exp.economic(d[0],exp.price,d[3],d[4])[0]
            calibration.append((m,exp.ramp,d[8],cost))
        pd.DataFrame(calibration,columns=["method","design_slew_kW_per_slot","before_USD","after_USD"]).to_csv(OUT/"r7_design_day_cost.csv",index=False)
        prices=pd.read_csv(OUT/"historic_np15_hourly.csv")
        rows=[]
        for j,(date,bp,bq) in enumerate(background_records()):
            hourly=prices[prices.date==date].sort_values("hour")
            if hourly.hour.tolist()!=list(range(24)):raise ArithmeticError("Incomplete dated forecast")
            price=np.repeat(hourly.NP15_USD_MWh.to_numpy(),12)
            for m in METHODS[j%4:]+METHODS[:j%4]:
                p,request,node,service,bat,*_=fixed[m]
                timings=[]
                for _ in range(3 if compiled else 1):
                    tic=perf_counter();q,v,amps=project(p,request,bp,bq,node,exp.solver);timings.append((perf_counter()-tic)*1000.)
                elapsed=float(np.median(timings))
                if compiled:
                    ref=complex_radial(bq,bp,p,q,node)
                    if np.max(abs(ref[0]-v))>2e-9 or np.max(abs(ref[1]-amps))>2e-6:raise ArithmeticError("Fixed day independent replay")
                cash,energy,throughput=exp.economic(p,price,service,bat)
                rows.append(dict(date=date,method=m,group="settled",cost_USD=cash,energy_USD=energy,
                                 service_USD=service,throughput_USD=throughput,elapsed_ms=elapsed,
                                 grid_s=elapsed/1000.,**feeder(v,amps),**detail[m]))
                rows.append(exp.full(j,date,bp,bq,m,price))
            pd.DataFrame(rows).to_csv(DEST/"progress.csv",index=False)
            print("paired date",date,"completed",flush=True)
        frame=pd.DataFrame(rows)
        if len(frame)!=240 or frame.duplicated(["date","method","group"]).any():raise ArithmeticError("Missing dated decision")
        frame.to_csv(OUT/("r7_paired_days.csv" if compiled else "r7_paired_days_first.csv"),index=False)


if __name__=="__main__":
    run()
