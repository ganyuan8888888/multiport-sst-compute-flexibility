"""Paired power-service metrics, frequency-constrained compensation and robust witness checks."""
from time import perf_counter
from itertools import product
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT,DT
from network import background,sweep
from electrical import electrical_input,BusModel,CELLS,R_WIND,TAUS
from thermal import mission
from recovery_geometry import ForwardOracle
from recovery import kernel,EMAX,HOTMAX,replay
from sampled_ports import HoldSystem,loss_factor,positive_residual,aggregate_bound,StorageWindow,constrained_spectrum
from mission_operating_atlas import background_records,complex_radial
from checkpoints import normal
from rack_transfer import rack_loads,preventive,TransferEquipment,decide_fault
from task_recovery import PortRecovery

METHODS=("M1","M2","M3","M4")

def normal_power(methods=METHODS,filename="normal_release_accounts.csv",policy=None):
    nominal=np.load(OUT/"day_M1.npz")
    # Common standing, already executable task placement; remove battery modulation.
    stand=nominal["load"]
    currents=[electrical_input(p*1000.)[1] for p in stand]
    tj,chip,_,_,_=mission(currents)
    standing=stand.sum(axis=1)+CELLS*(4*chip+R_WIND*np.asarray(currents)**2).sum(1)/1000.
    bg=background();rows=[];equip=TransferEquipment();rate=np.load(OUT/"day_input.npz")["price"]
    for m in methods:
        kw,activity,_,day=rack_loads(m);node=int(day["node"]);p=day["pg"]
        def guards(q):
            v,i,_=sweep(bg,p,q,node)
            return np.minimum.reduce([1.-np.hypot(p,q)/(1250.*v[:,node-1]),v.min(1)-.95,1.05-v.max(1),1.-i.max(1)/300.])
        grid=np.linspace(-1500.,1500.,121)
        enables=np.array([guards(np.full(288,q))>=-1.e-10 for q in grid])
        if not enables.any(0).all() or np.any((np.diff(enables.astype(int),axis=0)==1).sum(0)>1):
            raise ArithmeticError("P-Q import slice has a gap or an empty section")
        k=len(grid)-1-enables[::-1].argmax(0);lo=grid[k];hi=grid[np.minimum(k+1,len(grid)-1)]
        for _ in range(30):
            q=(lo+hi)*.5;ok=guards(q)>=-1e-10;lo=np.where(ok,q,lo);hi=np.where(ok,hi,q)
        if np.any(np.isfinite(lo)==False) or np.max(day["q"]-lo)>.01:raise ArithmeticError("Committed positive Q outside verified capability")
        for t in range(288):
            if (policy or m)=="M4":mask=preventive(kw[t],day["energy"][t],day["Tj"][t],activity[t],rate[t],equip)[0]
            elif m=="M1" and kw[t].sum()>.85*1250:mask=(15,15,15)
            else:mask=(0,0,0)
            n=sum(int(v).bit_count() if hasattr(int,"bit_count") else bin(int(v)).count("1") for v in mask)
            rows.append((m,t,p[t],standing[t],(standing[t]-p[t])*DT,lo[t],day["q"][t],n,
                         n*equip.armed_standby_w/1000.*DT,n*equip.armed_standby_w/1e6*DT*rate[t]))
    out=pd.DataFrame(rows,columns="method slot actual_pcc_kW standing_pcc_kW signed_release_kWh q_upper_kvar q_used_kvar standby_racks standby_kWh standby_USD".split())
    out.to_csv(OUT/filename,index=False)
    if "M4" not in methods:return out
    verify=pd.read_csv(OUT/"q_support_intervals.csv").query("case=='recorded' and direction=='upper'").sort_values("slot")
    if np.max(abs(verify.q_kvar.to_numpy()-out[out.method=="M4"].q_upper_kvar.to_numpy()))>.02:raise ArithmeticError("Independent Q search mismatch")

class SelectedBand(StorageWindow):
    def bounds(self):
        matrix,lo,hi=super().bounds()
        # Real part followed by imaginary part, three ports at each frequency.
        bad=np.repeat(self.frequencies>4.,3)
        cut=np.eye(2*len(bad))[np.r_[bad,bad]]
        return np.vstack((matrix,cut)),np.r_[lo,np.zeros(len(cut))],np.r_[hi,np.zeros(len(cut))]

def spectrum_rows(tag="M4",prefix=""):
    day=np.load(OUT/f"day_{tag}.npz");slot=int(day["alpha"].argmin());m=BusModel(day["load"][slot]*1000,day["battery"][slot]*1000)
    hold=HoldSystem.discretize(m.A,m.B,.002);f=np.array([1.,3.,7.,12.])
    g=[loss_factor(m,h,R_WIND,orders=63,hold=hold) for h in f]
    source=np.array([6600.,4400.,2600.,1600.])*np.exp(1j*np.array([.31,1.20,-.45,.72]))
    ref=source[:,None]*np.ones((1,3))/3.;rows=[]
    frequency_checks=[];optimization_checks=[]
    for name,w,cap,band in [
        ("Balanced",np.ones(3)/3,15.,False),("Localized",[.05,.90,.05],15.,False),
        ("Zero sum",[1.,-.65,-.35],15.,False),("Phase skew",np.c_[np.exp(1j*f/4),np.full(4,.35j),1.-np.exp(1j*f/4)-.35j],15.,False),
        ("Nonzero aggregate",[.05,1.15,.05],15.,False),("Power limited",[.05,.90,.05],.5,False),
        ("Energy limited",[.05,.90,.05],15.,False),("Band limited",[.05,.90,.05],15.,True)]:
        demand=source[:,None]*np.asarray(w)
        # Preserve the aggregate exactly for the zero-sum perturbation: its matched aggregate-only prediction is zero.
        agg_ref=np.zeros_like(source) if name=="Zero sum" else ref.sum(1)
        physical=np.array([aggregate_bound(factor,x) for factor,x in zip(g,demand)])
        actual,agg,bound=physical.sum(0)
        ideal=sum(positive_residual(a,x)[0] for a,x in zip(g,demand))
        initial=35.00010 if name=="Energy limited" else 100.
        limit=(SelectedBand if band else StorageWindow)(f,1.,np.zeros(3),np.full(3,cap*1000),np.full(3,initial),np.full(3,35.),np.full(3,175.),np.full(3,1.8e5),1/(2*np.pi*TAUS))
        command,stats=constrained_spectrum(g,demand,limit)
        if band and np.max(abs(command[f>4]))>1.e-6:raise ArithmeticError("Command outside enabled spectral bands")
        feasible=stats["constrained_loss_W"]
        if prefix=="issued_":
            from r2_spectral_validation import certify
            details,rounds=certify(name,slot,f,g,demand,limit,feasible)
            frequency_checks.extend(details);optimization_checks.extend(rounds)
            bound=sum(row["upper_W"] for row in details)
            ideal=sum(row["ideal_floor_W"] for row in details)
            feasible=rounds[-1]["feasible_loss_W"]
        if abs(actual-agg)>bound+1e-9 or feasible<ideal-1e-9:raise ArithmeticError("Spectral theorem inequality failed")
        rows.append((name,slot,cap,(initial-35.)*1000,4. if band else 12.,np.max(abs(agg_ref-demand.sum(1)))/1000,actual,agg,abs(actual-agg),bound,ideal,feasible))
    pd.DataFrame(rows,columns="case slot power_cap_kW usable_discharge_Wh highest_enabled_Hz max_aggregate_error_kW raw_loss_W aggregate_loss_W absolute_loss_error_W upper_W ideal_floor_W feasible_loss_W".split()).to_csv(OUT/(prefix+"planned_spectrum_bounds.csv"),index=False)
    if frequency_checks:
        pd.DataFrame(frequency_checks).to_csv(OUT/"r2_frequency_checks.csv",index=False)
        pd.DataFrame(optimization_checks).to_csv(OUT/"r2_compensation_iterations.csv",index=False)

def witnesses():
    cases=pd.read_csv(OUT/"explicit_recovery_witnesses.csv");rows=[];paths=[]
    for w in cases.itertuples():
        c=w.capacity;e=int(round(w.energy_kWh/1.5));h=w.heat_class;q=w.debt
        # Earliest robust completion by forward state search, independently of the inverse kernel.
        forward=ForwardOracle(c);earliest=next((5*k for k in range(1,7) if forward.feasible(e,h,0,q,k)),np.nan)
        if not (np.isnan(earliest) and pd.isna(w.firm_minutes) or earliest==w.firm_minutes):raise ArithmeticError("Deadline witness changed")
        base=forward.boundary(e,h,0,6)
        def bound(C,E,T):return ForwardOracle(C).boundary(E,T,0,6)
        plus_cap=bound(c+1,e,h)-base
        plus_energy=bound(c,min(e+1,EMAX),h)-base
        cooling=bound(c,e,max(h-1,0))-base
        for shocks in product((0,1),repeat=6):
            trajectory=replay(c,e,h,q,shocks)
            rem=trajectory[:,0]
            clear=next((5*k for k in range(len(rem)) if not rem[k:].any()),np.nan)
            paths.append((w.state,w.failed_port,"".join(map(str,shocks)),int(rem[-1]),clear))
        recovered=sum(x[3]==0 for x in paths[-64:])
        if (recovered==64)!=bool(w.forward):raise ArithmeticError("Pathwise certificate mismatch")
        rows.append((w.state,w.failed_port,base,q,earliest,plus_cap,plus_energy,cooling,recovered))
    pd.DataFrame(paths,columns="state failed_port shock_path final_debt clearance_min".split()).to_csv(OUT/"explicit_forward_paths.csv",index=False)
    pd.DataFrame(rows,columns="state failed_port boundary debt firm_min capacity_relief energy_relief cooling_relief successful_paths".split()).to_csv(OUT/"recovery_witness_relief.csv",index=False)

def clocks():
    historic=pd.read_csv(OUT/"historical_30d_grid.csv");pressure=pd.read_csv(OUT/"out_of_sample_smart.csv")
    records=[]
    dates=background_records();days={m:np.load(OUT/f"day_{m}.npz") for m in METHODS}
    for date,bp,bq in dates:
        for m,day in days.items():
            start=perf_counter()
            v,i,loss=complex_radial(bq,bp,day["pg"],day["q"],int(day["node"]))
            elapsed=1000*(perf_counter()-start)
            row=historic[(historic.method==m)&(historic.date==str(date))].iloc[0]
            if abs(v.min()-row.vmin)>1.e-9:raise ArithmeticError("30-day replay changed")
            records.append(("historical",m,str(date),elapsed))
    pd.DataFrame(records,columns="case method sample decision_ms".split()).to_csv(OUT/"historical_solve_times.csv",index=False)

def matched_standby(methods=("M3","M4"),filename="matched_six_rack_allocation.csv"):
    out=[];equipment=TransferEquipment()
    for m in methods:
        policy="M4" if m.startswith("M4") else m
        foundation=rack_loads(m);jobs=normal(m,save=False)
        for slot in (48,96,144,168,216,252):
            # Two of four racks per port. Fixed rotation is independent of load and future fault.
            pair=((1<<(slot//6%4))|(1<<((slot//6+1)%4)));fixed=(pair,pair,pair)
            for rule,model,override in (("Fixed six",policy,fixed),("Risk allocated","M4",None)):
                previous=None
                for f in range(3):
                    mask,route,circuit,_,_=decide_fault(model,slot,f,foundation,override=override,arm_limit=6)
                    if previous is not None and mask!=previous:raise ArithmeticError("Noncausal rack reservation")
                    previous=mask
                    n=sum(bin(v).count("1") for v in mask)
                    if n>6:raise ArithmeticError("Unequal standby budget")
                    cohort=PortRecovery(m,f,slot,6,jobs,wiring=(route,circuit,foundation[0]))
                    z,_=cohort.run()
                    out.append((m,slot,f+1,rule,n,z["all_restored"],z["final_debt_server_s"],z["recovery_electricity_USD"]))
    pd.DataFrame(out,columns="schedule slot fault_port allocation armed restored debt_server_s cost_USD".split()).to_csv(OUT/filename,index=False)

if __name__=="__main__":
    import sys
    actions={"normal":normal_power,"bounds":spectrum_rows,"witness":witnesses,"clocks":clocks,"standby":matched_standby}
    with threadpool_limits(1):
        for key in sys.argv[1:] or list(actions):actions[key]();print(key,flush=True)
