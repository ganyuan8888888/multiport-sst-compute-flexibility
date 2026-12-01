"""Bracket the initial temperature offset that exhausts a postfault thermal margin."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from bus_integrator import njit
from electrical import device
from thermal import RTH,TAU,RSINK,TSINK
from isolation_physics import IsolatedTransformer, WindingState
from region_certificate import history
from inputs import OUT

@njit(cache=True)
def peak_temperature(theta,sink,ambient,offset,curr,fault,parts):
    poles=theta.copy()
    plate=sink+offset
    step=15./parts
    a=np.exp(-step/TAU);b=np.exp(-step/TSINK)
    t=ambient+poles.sum(1)+plate
    peak=t.max();at=0.
    temperatures=np.array([25.,75.,125.,175.])
    resistances=np.array([.008,.0098,.0124,.0157])
    for k in range(len(curr)):
        i=curr[k]
        comm=np.interp(i*np.sqrt(2.),np.array([0.,25.,75.,150.,225.,300.]),
                       np.array([.52,1.02,2.02,3.37,5.06,6.95]))*.001*20000.*800./600.
        for h in range(parts):
            for j in range(40):
                power=.5*i**2*np.interp(t,temperatures,resistances)+comm*(1.+.0011*(t-25.))
                power[fault+1]=0.
                nextp=a*poles+(1.-a)*RTH*power.reshape((4,1))
                nexts=b*plate+(1.-b)*4.*RSINK*power.sum()
                endpoint=ambient+nextp.sum(1)+nexts
                error=np.max(np.abs(endpoint-t));t=endpoint
                if error<1e-10:break
            poles=nextp;plate=nexts
            if t.max()>peak:
                peak=t.max();at=15.*k+(h+1)*step
    return peak,at


def run():
    data=pd.read_csv(OUT/"coordinated_recovery_missions.csv")
    factors=pd.read_csv(OUT/"r19b_storage_heat_factors.csv")
    day=dict(np.load(OUT/"day_M4ramp14.npz"));rows=[]
    for (slot,port),cases in factors.groupby(["slot","failed_port"]):
        trace=data[(data.slot==slot)&(data.port==port)].sort_values("sec")
        load=trace[["load_"+p for p in "ABC"]].to_numpy()
        request=load-450.*trace[["util_"+p for p in "ABC"]].to_numpy()
        fault=port-1
        tr=IsolatedTransformer(fault,WindingState.OPEN)
        initial=history(day,slot)
        for (capacity,soc),ref in cases.groupby(["capacity_per_bank_kWh","initial_SOC"]):
            energy=np.full(3,capacity*soc);rms=[];eff=np.sqrt(.85);dt=15/3600.
            for p,u in zip(load,request):
                actual=np.clip(u,-np.minimum(100.,(capacity-energy)/dt/eff),np.minimum(100.,energy*eff/dt))
                actual[fault]=0.
                energy-=np.where(actual>=0.,actual/eff,actual*eff)*dt
                rms.append(tr.solve(1000.*(p-actual)).rms_a)
            amps=np.array(rms)
            def trace_peak(delta,parts):
                return peak_temperature(initial.theta,float(initial.sink),float(initial.ambient),delta,amps,fault,parts)
            for z in ref.itertuples():
                if abs(trace_peak(z.initial_plate_offset_K,1)[0]-z.peak_junction_C)>1e-7:
                    raise ArithmeticError("The refined solver differs from the three archived temperatures")
            levels=[]
            for n in (1,2,4,8):
                root=brentq(lambda v:trace_peak(v,n)[0]-88.,0.,64.,xtol=1e-7)
                lower=root-.0005;upper=root+.0005
                left=trace_peak(lower,n)[0];right=trace_peak(upper,n)[0]
                if not left < 88. < right:raise ArithmeticError("Invalid hot/cold bracket")
                levels.append(root)
            rows.append((slot,port,capacity,soc,*levels,lower,upper,left,right,trace_peak(root,8)[1],ref.robust_recoverable_units.min(),ref.robust_recoverable_units.max()))
    table=pd.DataFrame(rows,columns="slot failed_port capacity_kWh soc limit_15s_K limit_7p5s_K limit_3p75s_K limit_1p875s_K lower_offset_K upper_offset_K lower_peak_C upper_peak_C peak_time_s min_discrete_debt_capacity max_discrete_debt_capacity".split())
    if len(table)!=54:raise ArithmeticError("Incomplete continuous threshold study")
    table.to_csv(OUT/"r19b_continuous_heat_threshold.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
