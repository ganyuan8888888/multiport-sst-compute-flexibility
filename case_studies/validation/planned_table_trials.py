"""Numerical quantities defined in the submitted R4 and R5 templates."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import VDC,CELLS,terminal
from network import background,sweep
from region_certificate import external_state,Tile,evaluate
from support_certification import PointReplay
from certified_operating_query import AdmittedCommand

METHODS=("M1","M2","M3","M4ramp14")

def section(spec,tag="M4ramp14"):
    label,slot=spec
    day=np.load(OUT/f"day_{tag}.npz");cond=external_state(tag,slot)
    central=(day["load"][slot]-day["battery"][slot])*1000.
    pb=central[1];q=700000.
    if label=="small":
        root=Tile(np.r_[central[0]-5000,pb-3500,q-2500],np.r_[central[0]+5000,pb+3500,q+2500])
        coords=np.linspace(root.low[0],root.high[0],81)
    else:
        root=Tile(np.array([20000.,20000.,-400000.]),np.array([420000.,420000.,700000.]))
        coords=np.arange(-40000.,470001.,5000.)
    oracle=PointReplay(cond)
    truth=np.array([oracle.allowed(x,pb,q) for x in coords])
    queue=[root];intervals=[];tic=perf_counter_ns()
    while queue:
        cell=queue.pop()
        if not (cell.low[1]<=pb<=cell.high[1] and cell.low[2]<=q<=cell.high[2]):continue
        if evaluate(cell,cond)["accepted"]:
            intervals.append((cell.low[0],cell.high[0]))
        elif cell.depth<11:queue.extend(cell.children(root.high-root.low))
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    lower=np.array([s[0] for s in merged])
    upper=np.array([s[1] for s in merged])
    offline=(perf_counter_ns()-tic)*1e-9
    timings=[];decisions=[]
    for x in coords:
        tic=perf_counter_ns()
        i=lower.searchsorted(x,side="right")-1
        ok=i>=0 and x<=upper[i]
        timings.append((perf_counter_ns()-tic)*1e-3);decisions.append(ok)
    mask=np.array(decisions)
    if np.any(mask&~truth):raise ArithmeticError("R4 reference comparison contradicted certificate")
    if truth.any():
        if mask.any():gap=((coords[mask].min()-coords[truth].min())+(coords[truth].max()-coords[mask].max()))/2000.
        else:gap=np.ptp(coords[truth])/2000.
    else:gap=np.nan
    return label,slot,len(intervals),int(mask.sum()),int(truth.sum()),int((mask&~truth).sum()),gap,offline,np.mean(timings)

def clocks():
    from feeder_voltage_experiment import saturation
    bg=background();admitted=AdmittedCommand();rows=[];fields={}
    for m in METHODS:
        day=dict(np.load(OUT/f"day_{m}.npz"));node=int(day["node"])
        actual_v=[];actual_q=[]
        for t,p in enumerate(day["pg"]):
            i_bus=np.hypot(p,day["q"][t])/(np.sqrt(3.)*12.66*day["v"][t,node-1])
            bus_currents=abs(CELLS*terminal(day["phase"][t])[1:])/VDC
            kcl=(day["load"][t]-day["battery"][t])*1000./VDC
            if np.max(abs(bus_currents-abs(kcl)))>1e-5:raise ArithmeticError("Port-current balance failed")
            tic=perf_counter_ns()
            if m==METHODS[-1]:
                en=day["energy"][t-1] if t else np.full(3,100.)
                temp=day["Tj"][t-1] if t else np.full(4,38.)
                q=admitted.query(t,day["load"][t],day["seats"][t],day["pending"][t],en,temp)
                if q is None:raise ArithmeticError("No certified online action")
            else:
                q=0.;weight=1. if m=="M3" else .85
                for j in range(10):
                    v=sweep(np.repeat(bg[t],2),np.repeat(p,2),np.array([q,q+1]),node)[0]
                    du=v[1]-v[0];step=-np.dot(v[0]-1.,du)/(du@du+1.2e-9/weight)
                    cap=np.sqrt(max(0.,(1250.*v[0,node-1])**2-p**2))
                    nxt=np.clip(q+step,-cap,cap)
                    if abs(nxt-q)<.005:
                        q=nxt;break
                    q=nxt
            volt,amp,_=sweep(bg[t],p,q,node)
            if max(abs(volt[0]-day["v"][t]))>3e-6 or abs(q-day["q"][t])>.012:
                raise ArithmeticError("Issued nominal command differs from recorded policy")
            excess=np.hypot(p,q)-1250.*volt[0,node-1]
            if excess>1.e-7:
                q=float(saturation(np.array([p]),np.array([q]),np.array([bg[t]]),node,1.04)[0])
                volt,amp,_=sweep(bg[t],p,q,node)
            if np.hypot(p,q)>1250.*volt[0,node-1]+1e-6 or amp.max()>300.:
                raise ArithmeticError("Online dispatch exceeded the common hardware limits")
            elapsed=(perf_counter_ns()-tic)*1e-6
            i_bus=np.hypot(p,q)/(np.sqrt(3.)*12.66*volt[0,node-1])
            rows.append((m,t,elapsed,i_bus,*bus_currents,excess,q,volt[:,1:].min(),abs(volt[:,1:]-1).max()))
            actual_v.append(volt[0]);actual_q.append(q)
        fields[m+"_v"]=np.array(actual_v);fields[m+"_q"]=np.array(actual_q)
    pd.DataFrame(rows,columns="method slot decision_with_AC_ms ac_rms_A dc_A_A dc_B_A dc_C_A raw_capacity_excess_kVA delivered_Q_kvar minimum_pu maximum_abs_dev_pu".split()).to_csv(OUT/"planned_port_and_online.csv",index=False)
    np.savez_compressed(OUT/"planned_metered_feeder.npz",**fields)

def historical_solve(issued=False):
    from mission_operating_atlas import background_records,complex_radial
    data=background_records();rows=[];settlements=[]
    prices=pd.read_csv(OUT/"historic_np15_hourly.csv").sort_values(["date","hour"])
    if set(prices.date)!=set(date for date,_,_ in data):raise ArithmeticError("Price and feeder operating dates differ")
    if issued:
        from requalified_normal import CASES
        from rack_transfer import TransferEquipment
        schedules=CASES
        measured=pd.read_csv(OUT/"requalified_normal_slots.csv")
        metrics=pd.read_csv(OUT/"requalified_normal_metrics.csv").set_index("method")
    else:schedules={m:m for m in METHODS}
    for m,tag in schedules.items():
        d=np.load(OUT/f"day_{tag}.npz");node=int(d["node"])
        if issued:
            ledger=measured[measured.method==m].sort_values("slot")
            if len(ledger)!=288:raise ArithmeticError("Missing measured day")
            p=ledger.grid_kW.to_numpy();request=ledger.reactive_kvar.to_numpy()
            consumed=p/12.;standby=np.full(288,9*TransferEquipment().armed_standby_w/12000.)
            other=d["fees"][1:4].sum();old_bill=float(metrics.loc[m,"metric_1"])
        else:
            p=d["pg"];request=d["q"]
            account_name="coordinated_release_accounts" if m==METHODS[-1] else "normal_release_accounts"
            account=pd.read_csv(OUT/(account_name+".csv")).query("method==@m").sort_values("slot")
            if len(account)!=288:raise ArithmeticError("Standby ledger is incomplete")
            old_bill=d["fees"].sum()+account.standby_USD.sum();standby=account.standby_kWh.to_numpy()
            consumed=p/12.+standby;other=d["fees"][1:].sum()
        for date,bp,bq in data:
            tariff=prices[prices.date==date]
            if len(tariff)!=24 or tariff.hour.tolist()!=list(range(24)):raise ValueError("Missing market hours")
            price=np.repeat(tariff.NP15_USD_MWh.to_numpy(),12)
            energy_cost=consumed*price/1000.
            bill=other+energy_cost.sum()
            resolution=abs(consumed).sum()*tariff.price_resolution_USD_MWh.max()/1000.
            for slot in range(288):
                settlements.append((m,date,slot,consumed[slot]-standby[slot],standby[slot],price[slot],energy_cost[slot]))
            tic=perf_counter_ns()
            # Minimise squared departure from the issued reactive schedule on the
            # realized day. The current-limited scalar optimum is its projection.
            q=request.copy()
            for it in range(40):
                v,amps,_=complex_radial(bq,bp,p,q,node)
                cap=np.sqrt(np.maximum(0.,(1250.*v[:,node-1])**2-p**2))
                nxt=np.clip(request,-cap,cap)
                if np.max(abs(nxt-q))<1e-7:break
                q=nxt
            else:raise ArithmeticError("Historical online current constraint did not converge")
            if np.any(np.hypot(p,q)>1250.*v[:,node-1]+1e-6):raise ArithmeticError("Historical AFE guard")
            ms=(perf_counter_ns()-tic)*1e-6
            rows.append((m,date,ms,int(((v[:,1:]<.95)|(v[:,1:]>1.05)).any(1).sum())*5,
                int((amps>300).any(1).sum())*5,bill,it+1,old_bill,energy_cost.sum(),other,resolution))
    prefix="issued_" if issued else ""
    pd.DataFrame(rows,columns="method date online_day_ms voltage_bad_min current_bad_min daily_USD iterations fixed_tariff_USD energy_USD other_USD price_digitization_bound_USD".split()).to_csv(OUT/(prefix+"planned_30_day_solve.csv"),index=False)
    pd.DataFrame(settlements,columns="method date slot site_kWh standby_kWh USD_per_MWh cost_USD".split()).to_csv(OUT/(prefix+"historical_daily_settlement_detail.csv"),index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        samples=[("small",168)]+[("full",t) for t in range(0,288,6)]
        with ProcessPoolExecutor(4) as pool: sections=list(pool.map(section,samples,chunksize=2))
        pd.DataFrame(sections,columns="scope slot cells accepted reference false_positive direction_error_kW offline_s online_us".split()).to_csv(OUT/"planned_partition_scales.csv",index=False)
        clocks()
        historical_solve()
