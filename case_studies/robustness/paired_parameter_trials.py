"""Common manufacturing, cooling, traffic and recovery uncertainty applied upstream of all policies."""
from functools import lru_cache
from time import perf_counter
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import FS,VDC,CELLS,B,L,R_WIND,terminal,exact_cycle,device,BusModel
from region_certificate import history
from thermal import RTH,TAU,RSINK,TSINK
from checkpoints import normal
from fabric import DirectedTopology
from task_recovery import PortRecovery
from rack_transfer import decide_fault,rack_loads,TransferEquipment

def uncertain_power(load,battery,leak,memory,rth,ambient):
    mag=L[0,1];lmat=mag*np.ones((4,4))+np.diag(leak*(L.diagonal()-mag))
    inv=np.linalg.inv(lmat)
    def error(u):
        return -CELLS*terminal(np.r_[0.,u],binv=inv)[1:]-(load-battery)*1000.
    solution=root(error,np.zeros(3),tol=1e-10)
    if abs(error(solution.x)).max()>.001:raise ArithmeticError("Perturbed phase-shift solution left the power branch.")
    phase=np.r_[0.,solution.x]
    terminal_w,curr=exact_cycle(phase/(2*np.pi),np.full(4,VDC),inv)
    if abs(-terminal_w[1:]*CELLS-(load-battery)*1000.).max()>.002:
        raise ArithmeticError("Independent event integration missed the power target.")
    a=np.exp(-300./(TAU*rth));b=np.exp(-300./(TSINK*rth))
    t=ambient+memory.theta.sum(axis=1)+memory.sink
    for _ in range(35):
        chip=device(curr,t)
        theta=a*memory.theta+(1-a)*RTH*rth*chip[:,None]
        plate=b*memory.sink+(1-b)*RSINK*rth*4*chip.sum()
        new=ambient+theta.sum(axis=1)+plate
        if np.max(abs(t-new))<1e-9:break
        t=new
    else:raise ArithmeticError("Uncertainty thermal fixed point failed.")
    watts=CELLS*np.sum(R_WIND*curr**2+4*chip)
    return curr,new,watts

@lru_cache(maxsize=8)
def context(m):
    return rack_loads(m)

def method_trials(m,policy=None,rack_masks=None,record_arming=False,sample_seed=14323):
    with threadpool_limits(1):
        design=qmc.Sobol(8,scramble=True,seed=sample_seed).random_base2(5)
        f=context(m);day=f[3];price=np.load(OUT/"day_input.npz")["price"]
        times=np.array([48,96,144,168,216,252]);out=[]
        for i,x in enumerate(design):
            slot=times[min(int(x[0]*6),5)]
            port=min(int(x[1]*3),2)
            leak=.88+.24*x[2:6]
            rh=.78+.44*x[6];bw=.60+.65*x[7]
            # Recompute successful normal checkpoint receipts for this fabric, before removing the port.
            history_net=normal(m,save=False,topology=DirectedTopology.cluster(uplink_gbps=200*bw,checkpoint_gbps=80*bw))
            temp=history(day,slot);load=day["load"][slot];bat=day["battery"][slot]
            current,hot,loss=uncertain_power(load,bat,leak,temp,rh,38.)
            before=perf_counter()
            fixed={} if rack_masks is None else {"override":rack_masks[slot]}
            armed,route,held,risk,emergency=decide_fault(policy or m,slot,port,f,**fixed)
            case=PortRecovery(m,port,slot,6,history_net,link_scale=bw,wiring=(route,held,f[0]))
            row,path=case.run()
            decision_s=perf_counter()-before
            energy_cost=price[slot]*((load-bat).sum()+loss/1000.)/(12*1000.)
            safeguard=(current.max()<=32.0) and (hot.max()<=100.)
            out.append((m,i,slot,port+1,*leak,rh,bw,current.max(),hot.max(),loss,energy_cost,row["recovery_electricity_USD"],
                        row["rollback_at_fault_server_s"],row["final_debt_server_s"],row["all_restored"],safeguard,
                        energy_cost+row["recovery_electricity_USD"],decision_s))
            if record_arming:
                count=sum(bin(int(mask)).count("1") for mask in armed)
                standby=count*TransferEquipment().armed_standby_w*price[slot]/12.e6
                out[-1]+=(*armed,count,standby)
        return out

def thermal_and_load_slice():
    # Freeze the workpoint at 14:00, recompute actual AC current headroom and spectral return distance.
    from case_flex_slices import GridCapability,SourceHeat,TerminalSection
    g=GridCapability();rows=[]
    loads=np.linspace(.74,1.46,41);clock=[48,96,144,168,216,252]
    for m in ("M1","M2","M3","M4"):
        d=dict(np.load(OUT/f"day_{m}.npz"))
        for t in clock:
            mem=history(d,t)
            for factor in loads:
                p=d["load"][t]*factor
                bat=d["battery"][t]
                sect=TerminalSection.make(p-bat,bat,mem)
                source=SourceHeat.from_temperature(54.)
                cap,grid,loss=g.apparent_current(sect,source,g.maximum)
                rows.append((m,t,factor,sect.decay if hasattr(sect,"decay") else BusModel(1000*p,1000*bat).alpha,
                             cap if sect.thermal_ok() else np.nan))
    pd.DataFrame(rows,columns=["method","slot","load_multiplier","decay_s","Qheadroom_kvar"]).to_csv(OUT/"paired_workload_flex.csv",index=False)

def main():
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for batch in ex.map(method_trials,("M1","M2","M3","M4")):rows.extend(batch)
    columns=["method","sample","slot","failed_port","leak_P","leak_A","leak_B","leak_C","thermal_factor","bandwidth_factor",
             "peak_A","peak_C","sst_loss_W","normal_slot_USD","recovery_USD","rollback_server_s","debt_server_s","restored","thermal_current_ok","slot_plus_recovery_USD","decision_replay_s"]
    pd.DataFrame(rows,columns=columns).to_csv(OUT/"paired_device_fabric_trials.csv",index=False)
if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "load" in sys.argv:thermal_and_load_slice()
        else:main()
