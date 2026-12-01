"""Re-optimize 30 matched dates under a 39-cohort release window and identical bank and AC ratings."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT, DT
from dispatch import assignment,base,energy_dispatch,profiles
from electrical import flow_phi,exact_cycle,R_WIND,CELLS,VDC
from commutation_surrogate import LossSurface
from preventive_voltage_response import derive_floors
from recovery import snapshot,kernel
from mission_operating_atlas import background_records,complex_radial
from literature_risk_control import solve_risk_reserve

METHODS=("M1","M2","M3","M4")
DEST=OUT/"historical_optimized"
def task_state(plan,inputs):
    jobs,context,idle,active=inputs
    seats=context["inference"].copy();duty=.86*seats;pending=np.zeros_like(seats)
    delayed=0.;moved=0.;service=0
    for (j,p,t),job in zip(plan,jobs.itertuples()):
        if j!=job.Index or not job.release<=t<=job.release+job.slack:raise ArithmeticError("Job identity or release")
        s=slice(t,t+job.duration);phase,rollback=profiles(job)
        seats[s,p]+=job.nodes;duty[s,p]+=job.nodes*phase;pending[s,p]+=job.nodes*rollback
        delayed+=(t-job.release)*job.nodes;moved+=(p!=job.home)*job.nodes*6.4;service+=job.duration*job.nodes
    if seats.max()>24 or service!=sum(jobs.nodes*jobs.duration):raise ArithmeticError("Service capacity or work balance")
    return dict(load=24*idle+duty*active+np.array([12.,15.,12.]),seats=seats,pending=pending),.005*(delayed+moved)

def grid_control(p,bg_p,bg_q,node,solver=complex_radial):
    q=np.zeros(len(p))
    for _ in range(20):
        v,_,_=solver(bg_q,bg_p,p,q,node);vp,_,_=solver(bg_q,bg_p,p,q+1.,node)
        ds=vp-v;change=-((v-1.)*ds).sum(1)/((ds*ds).sum(1)+1.2e-9)
        cap=np.sqrt(np.maximum(0.,(1250*v[:,node-1])**2-p*p))
        nxt=np.clip(q+change,-cap,cap)
        if np.max(abs(q-nxt))<.002:break
        q=nxt
    # Independently project the realized command until the AFE voltage-dependent rating holds.
    for _ in range(40):
        v,amps,_=solver(bg_q,bg_p,p,q,node)
        cap=np.sqrt(np.maximum(0.,(1250*v[:,node-1])**2-p*p));qnew=np.clip(q,-cap,cap)
        if np.max(abs(qnew-q))<1e-8:break
        q=qnew
    if (np.hypot(p,q)-1250*v[:,node-1]).max()>1.e-6:raise ArithmeticError("Delivered current limit")
    return q,v,amps

def boundary_balance(seats,pending,inference,en,temp):
    slack=10000
    initial_energy=np.full(3,100.)
    initial_temp=np.full(3,38.)
    for t in range(len(en)):
        energy=en[t-1] if t else initial_energy
        temperatures=temp[t-1,1:] if t else initial_temp
        for port in range(3):
            cap,e,h,debt=snapshot(port,seats[t],energy,temperatures,pending[t,port],inference[t])
            slack=min(slack,int(kernel(cap)[0,e,h,0]-debt))
    return slack

def unit(date_index,date,bg_p,bg_q,method,price,inputs,surface,ramps,all_jobs=False):
    full="M4ramp14" if method=="M4" else method
    nominal=np.load(OUT/f"assign_{full}.npz")["plan"];original=np.load(OUT/f"day_{full}.npz")
    # Pending releases rotate deterministically with calendar day; the other 351 jobs have already been issued.
    mutable=np.arange(len(nominal)) if all_jobs else np.flatnonzero(np.arange(len(nominal))%10==date_index%10)
    folder=DEST/(date+"_"+method);folder.mkdir(parents=True,exist_ok=True)
    tic=perf_counter()
    plan=assignment(method,output_file=folder/"jobs.npz",budget_s=24.,starting_plan=nominal,
                    price_override=price,movable_jobs=set(mutable.tolist()))
    kept=np.ones(len(nominal),bool);kept[mutable]=False
    if not np.array_equal(plan[kept],nominal[kept]):raise ArithmeticError("Changed a committed job")
    day,service_cost=task_state(plan,inputs);load=day["load"];t1=perf_counter()
    limits=target=floors=None
    if method=="M1":
        risk=solve_risk_reserve(day,ramps,price);limits=100.-np.repeat(risk.reserve_kW.to_numpy(),3)/3.
        target=np.repeat((risk.discharge_kW-risk.charge_kW).to_numpy(),3)
        risk.to_csv(folder/"reserve.csv",index=False)
    if method=="M4":floors,_=derive_floors(day,inputs[1]["inference"])
    bat,en=energy_dispatch(load,price,method,limits,floors,target)
    t2=perf_counter()
    phases=np.array([flow_phi(p*1e3) for p in load-bat])
    rms=np.array([exact_cycle(p/(2*np.pi),np.full(4,VDC))[1] for p in phases])
    try:
        chip,temp,damage,out=surface.mission(phases)
    except ArithmeticError as error:
        if str(error)!="Reduced electrothermal iteration failed":raise
        # Near the calibration hull, nearest-edge switching can make a fixed point discontinuous.
        # A complete detailed transient preserves thermal history through those slots.
        out=np.ones(len(phases),bool)
    if out.any():
        from commutation_losses import CellThermal
        from thermal import rainflow,relative_range
        model=CellThermal(surface.curves);thermal=[];losses=[]
        for phase in phases:
            step=model.advance(phase,300.)
            losses.append(step.losses.semiconductor.mean(1))
            thermal.append(step.temperature.mean(1))
        chip=np.asarray(losses);temp=np.asarray(thermal);damage=[]
        for p in range(4):
            cycles=rainflow(np.r_[38.,temp[:,p]])
            damage.append((relative_range(cycles[:,0],cycles[:,1])*cycles[:,2]).sum())
        damage=np.asarray(damage)
    dissipated=CELLS*(4.*chip+R_WIND*rms**2).sum(1)/1000
    p=(load-bat).sum(1)+dissipated
    from rack_transfer import TransferEquipment
    t3=perf_counter();q,v,amps=grid_control(p+9*TransferEquipment().armed_standby_w/1000.,bg_p,bg_q,int(original["node"]))
    t4=perf_counter()
    # All four pay for the same 9 physical standby racks at the metered idle demand used by the project.
    qstand=pd.read_csv(OUT/"coordinated_release_accounts.csv")
    if not (qstand.standby_racks>0).any():raise ArithmeticError("Missing standby power calibration")
    powered=qstand.query("standby_racks>0");ratio=(powered.standby_kWh/powered.standby_racks).to_numpy()
    if np.ptp(ratio)>1e-8:raise ArithmeticError("Standby rack draw varies; use per-slot measurement")
    idle_kwh=9*ratio[0]
    cash=(DT*p+idle_kwh)@price/1000.+service_cost+.012*DT*abs(bat).sum()
    bank_delta=100.+np.cumsum(np.where(bat>=0.,-bat/np.sqrt(.85),-bat*np.sqrt(.85))*DT,axis=0)-en
    if np.max(abs(bank_delta))>1e-5 or np.max(abs(en[-1]-100.))>1e-5:raise ArithmeticError("Bank energy mismatch")
    slack=boundary_balance(day["seats"],day["pending"],inputs[1]["inference"],en,temp)
    vbad=5*int(((v[:,1:]<.95)|(v[:,1:]>1.05)).any(1).sum());ibad=5*int((amps>300).any(1).sum())
    audit_seconds=perf_counter()-t4
    np.savez_compressed(folder/"decisions.npz",plan=plan,battery=bat,energy=en,site_kw=p,reactive_kvar=q,price=price,
            voltage=v,branch_A=amps,temperature_C=temp,phase=phases,work_seats=day["seats"],standby_kWh=idle_kwh,grid_revision=2)
    job=np.load(folder/"jobs.npz")
    return dict(date=date,method=method,cohorts=len(plan),outside_loss_hull_slots=int(out.sum()),released=len(mutable),moved=int(np.any(nominal!=plan,axis=1).sum()),
          tariff_hash=sha256(np.ascontiguousarray(price).tobytes()).hexdigest(),
          cost_USD=cash,energy_USD=(DT*p+idle_kwh)@price/1000.,service_cost_USD=service_cost,
          battery_cost_USD=.012*DT*abs(bat).sum(),damage_total=damage.sum(),violation_min=vbad,current_min=ibad,reverse_slack=slack,
          placement_gap=float(job["solver_gap"]),placement_s=t1-tic,storage_s=t2-t1,power_prediction_s=t3-t2,
          voltage_s=t4-t3,optimization_s=t4-tic,independent_balance_s=audit_seconds)

def run(dates=None,resume=False):
    DEST.mkdir(exist_ok=True)
    inputs=base();surface=LossSurface();ramps=np.load(OUT/"reference_M1_training_scenarios.npz")["ramps"]
    price_table=pd.read_csv(OUT/"historic_np15_hourly.csv")
    rows=[]
    for j,(date,bp,bq) in enumerate(background_records()):
        if dates and j+1 not in dates:continue
        price=np.repeat(price_table.query("date==@date").sort_values("hour").NP15_USD_MWh.to_numpy(),12)
        if len(price)!=288:raise ArithmeticError("Missing dated market price")
        for index in range(4):
            method=METHODS[(index+j)%4]
            receipt=DEST/(date+"_"+method)/"account.csv"
            if resume and receipt.is_file() and (receipt.parent/"decisions.npz").is_file():
                past=pd.read_csv(receipt).iloc[0].to_dict()
                with np.load(receipt.parent/"decisions.npz") as saved:
                    compatible=np.array_equal(saved["price"],price) and len(saved["plan"])==len(inputs[0])
                    if compatible and "grid_revision" not in saved:
                        # Upstream integer, bank and electrothermal decisions remain the issued inputs here.
                        prior=dict(saved)
                    else:
                        prior=None
                if compatible and prior is not None:
                    clock=perf_counter()
                    node=int(np.load(OUT/("day_"+("M4ramp14" if method=="M4" else method)+".npz"))["node"])
                    q,v,amps=grid_control(prior["site_kw"]+float(prior["standby_kWh"])/DT,bp,bq,node)
                    grid_seconds=perf_counter()-clock
                    day,_=task_state(prior["plan"],inputs)
                    reverse=boundary_balance(day["seats"],day["pending"],inputs[1]["inference"],prior["energy"],prior["temperature_C"])
                    prior.update(grid_revision=2,reactive_kvar=q,voltage=v,branch_A=amps)
                    target=receipt.parent/"decisions.npz";tmp=target.with_name("decisions_grid_pending.npz")
                    np.savez_compressed(tmp,**prior);tmp.replace(target)
                    past.update(voltage_s=grid_seconds,optimization_s=past["placement_s"]+past["storage_s"]+past["power_prediction_s"]+grid_seconds,
                        reverse_slack=reverse,violation_min=5*int(((v[:,1:]<.95)|(v[:,1:]>1.05)).any(1).sum()),current_min=5*int((amps>300).any(1).sum()))
                    pd.DataFrame([past]).to_csv(receipt,index=False)
                if compatible and past["method"]==method and past["date"]==date and past["released"]==39:
                    rows.append(past)
                    continue
            report=unit(j,date,bp,bq,method,price,inputs,surface,ramps)
            rows.append(report);pd.DataFrame([report]).to_csv(DEST/(date+"_"+method)/"account.csv",index=False)
            print(date,method,round(report["cost_USD"],3),report["moved"],flush=True)
    if dates:return
    all_days=pd.DataFrame(rows).sort_values(["date","method"])
    if len(all_days)!=120 or all_days.groupby("date").tariff_hash.nunique().max()!=1 or all_days.groupby("method").cost_USD.nunique().min()!=30:
        raise ArithmeticError("Unpaired or duplicate historical result")
    all_days.to_csv(OUT/"historical_optimized_days.csv",index=False)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--days",type=int,nargs="*");parser.add_argument("--resume",action="store_true");args=parser.parse_args()
    with threadpool_limits(1):run(args.days,args.resume)
