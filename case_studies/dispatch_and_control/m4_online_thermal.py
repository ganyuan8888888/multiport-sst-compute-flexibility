"""Temperature-dependent loss of all sixteen switches, with fixed commutation geometry per time step."""
import numpy as np
from numba import njit
from electrical import VDC,FS,exact_cycle
from commutation_losses import deadtime_charge


def coefficients(phases,curves):
    d=curves.data
    nt=len(phases);nr=len(d["rds_T_C"]);nd=len(d["diode_T_C"])
    conduction=np.zeros((nt,4,4,nr));diode=np.zeros((nt,4,4,nd))
    on=np.zeros((nt,4,4));off=np.zeros_like(on)
    signs=np.array([1.,-1.,-1.,1.])
    volt=np.full(4,VDC);ports=np.arange(4)
    for t,phase in enumerate(phases):
        lag=phase/(2*np.pi)
        _,_,knots,current,gate=exact_cycle(lag,volt,return_trace=True)
        for point,weight in ((.5*(1-np.sqrt(.6)),5/18),(.5,8/18),(.5*(1+np.sqrt(.6)),5/18)):
            amp=(1-point)*current[:-1]+point*current[1:]
            area=weight*np.diff(knots)[:,None]*amp**2
            r=np.stack([np.interp(np.abs(amp),d["rds_I_A"],y)*.008 for y in d["rds_normalized"]],axis=-1)
            conductive=gate[:,:,None]*signs>0.
            conduction[t]+=np.einsum("ip,ipk,ipj->pjk",area,r,conductive)
        for edge,offset in enumerate((0.,.5)):
            amps=np.array([np.interp((v+offset)%1.,knots,current[:,p]) for p,v in enumerate(lag)])
            mag=abs(amps)
            natural=[deadtime_charge(curves,float(a),edge==0,VDC,120e-9) for a in amps]
            block=np.array([v[0] for v in natural]);tdiode=np.array([v[1] for v in natural]);soft=np.array([v[2] for v in natural])
            e_on=FS*curves.turn_energy("on",mag,25.,block)/np.interp(25.,d["energy_T_C"],d["temp_on"])
            e_off=FS*curves.turn_energy("off",mag,25.,volt)/np.interp(25.,d["energy_T_C"],d["temp_off"])
            corr=FS*120.e-9*mag[:,None]**2*np.stack([np.interp(mag,d["rds_I_A"],y)*.008 for y in d["rds_normalized"]],axis=1)
            drops=FS*(tdiode*mag)[:,None]*np.stack([np.interp(mag,d["diode_A"],y) for y in d["diode_V"]],axis=1)
            for leg in (0,1):
                high=(edge==0)!=(leg==1)
                incoming=2*leg+int(not high);outgoing=2*leg+int(high)
                on[t,:,incoming]+=e_on;off[t,:,outgoing]+=e_off
                conduction[t,:,incoming]-=corr
                diode[t,ports,np.where(soft,incoming,outgoing)]+=drops
    return conduction,diode,on,off


@njit(cache=True)
def solve_thermal(conduction,diode,on,off,rtemp,dtemp,etemp,eon,eoff,rth,tau,dt):
    nt=len(on);temperatures=np.empty_like(on);losses=np.empty_like(on)
    poles=np.zeros((4,4,len(rth)));plate=0.;temp=np.full((4,4),38.)
    e=np.exp(-dt/tau);ep=np.exp(-dt/180.)
    for t in range(nt):
        for it in range(28):
            for p in range(4):
                for j in range(4):
                    tj=temp[p,j]
                    losses[t,p,j]=(max(0.,np.interp(tj,rtemp,conduction[t,p,j]))
                        +np.interp(tj,dtemp,diode[t,p,j])+on[t,p,j]*np.interp(tj,etemp,eon)+off[t,p,j]*np.interp(tj,etemp,eoff))
            heat=e*poles+(1-e)*losses[t].reshape(4,4,1)*rth
            cool=ep*plate+(1-ep)*.045*losses[t].sum()
            fresh=38.+heat.sum(2)+cool
            residual=np.max(np.abs(fresh-temp));temp=fresh
            if residual<5.e-7:break
        else:raise ValueError("Thermal fixed point failed")
        poles=heat;plate=cool;temperatures[t]=temp
    return temperatures,losses


def predict(phases,curves):
    c=curves.data
    temps,losses=solve_thermal(*coefficients(phases,curves),c["rds_T_C"],c["diode_T_C"].astype(float),
        c["energy_T_C"],c["temp_on"],c["temp_off"],c["foster_K_W"],c["foster_s"],300.)
    return dict(Tj=temps,Pchip=losses)


def verify():
    from inputs import OUT
    from commutation_losses import Curves
    from time import perf_counter
    import pandas as pd
    rows=[]
    for tag in ("M4thermalAllocation","M4firmReserve","M4deadlineService"):
        curve=Curves();ph=np.load(OUT/f"day_{tag}.npz")["phase"]
        ref=np.load(OUT/f"device_mission_{tag}.npz");start=perf_counter();v=predict(ph,curve)
        errors={key:np.max(abs(v[key]-ref[key])) for key in v}
        if max(errors.values())>2e-8:raise ArithmeticError((tag,errors))
        rows.append(dict(schedule=tag,points=ph.shape[0]*16,elapsed_s=perf_counter()-start,
                         maximum_temperature_error_K=errors["Tj"],maximum_switch_power_error_W=errors["Pchip"]))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/"m4_thermal_acceleration_check.csv",index=False);print(frame.to_string(index=False),flush=True)


if __name__=="__main__":verify()
