"""Batched exact four-bridge commutation intervals, including hard/soft transition energy."""
import numpy as np
from electrical import B,CELLS,FS,R_WIND,VDC
from m4_online_thermal import solve_thermal


def phase_solution(net_kW,inverse=B):
    target=1000.*np.asarray(net_kW,float)
    phase=np.zeros((len(target),4))
    coupling=-inverse*VDC**2/(2*np.pi*FS)*CELLS
    for _ in range(12):
        d=phase[:,None,:]-phase[:,:,None]
        residual=-(coupling*d*(1.-abs(d)/np.pi)).sum(2)[:,1:]-target
        if np.max(abs(residual))<1.e-8:break
        slope=coupling*(1.-2.*abs(d)/np.pi)
        jac=np.eye(4)[None,:,:]*slope.sum(2)[:,:,None]-slope
        phase[:,1:]-=np.linalg.solve(jac[:,1:,1:],residual[:,:,None])[:,:,0]
    else:raise ArithmeticError("Power transfer failed to converge")
    if np.max(abs(phase))>1.5:raise ArithmeticError("Outside certified phase branch")
    return phase


def intervals(phase,inverse=B):
    lag=phase/(2*np.pi);n=len(lag)
    offsets=np.array([0.,.5,.5,1.])
    times=np.round((lag[:,:,None]+offsets)%1,13).reshape(n,-1)
    # Coincident switch edges have zero duration. Keeping the duplicate entries
    # permits a common batch shape with the same interval integrals.
    knots=np.sort(np.column_stack((np.zeros(n),np.ones(n),times)),axis=1)
    width=np.diff(knots,axis=1)
    phase_in_period=(.5*(knots[:,1:]+knots[:,:-1])[:,:,None]-lag[:,None,:])%1.
    gate=np.where(phase_in_period<.5,1.,-1.)
    increments=(gate*VDC)@inverse.T*width[:,:,None]/FS
    current=np.concatenate((np.zeros((n,1,4)),np.cumsum(increments,axis=1)),axis=1)
    current-=np.sum(.5*(current[:,1:]+current[:,:-1])*width[:,:,None],axis=1)[:,None,:]
    lhs,rhs=current[:,:-1],current[:,1:]
    rms=np.sqrt(np.sum(width[:,:,None]*(lhs*lhs+lhs*rhs+rhs*rhs)/3,axis=1))
    return lag,knots,width,gate,current,rms


def dc_losses(net_kW,curves):
    lag,knots,width,gate,current,rms=intervals(phase_solution(net_kW))
    n=len(lag);d=curves.data
    conduction=np.zeros((n,4,4,len(d["rds_T_C"])))
    diode=np.zeros((n,4,4,len(d["diode_T_C"])))
    on=np.zeros((n,4,4));off=np.zeros_like(on)
    conducting=gate[:,:,:,None]*np.array([1.,-1.,-1.,1.])>0
    for x,w in ((.5*(1-np.sqrt(.6)),5/18),(.5,8/18),(.5*(1+np.sqrt(.6)),5/18)):
        amp=(1-x)*current[:,:-1]+x*current[:,1:]
        area=w*width[:,:,None]*amp**2
        r=np.stack([np.interp(abs(amp),d["rds_I_A"],row)*.008 for row in d["rds_normalized"]],axis=-1)
        conduction+=np.einsum("tip,tipk,tipj->tpjk",area,r,conducting,optimize=True)
    times=np.arange(n)[:,None];ports=np.arange(4)[None,:]
    voltage,charge=curves.node_curve(VDC);blank=120.e-9
    for edge,offset in enumerate((0.,.5)):
        at=(lag+offset)%1.
        index=np.clip(np.sum(knots[:,:,None]<=at[:,None,:],axis=1)-1,0,width.shape[1]-1)
        h=width[times,index]
        frac=np.divide(at-knots[times,index],h,out=np.zeros_like(at),where=h>0)
        amps=(1-frac)*current[times,index,ports]+frac*current[times,index+1,ports]
        mag=abs(amps);natural=amps if edge else -amps
        delivered=np.maximum(natural,0.)*blank
        soft=delivered>=charge[-1]
        block=VDC-np.interp(delivered,charge,voltage)
        diode_time=np.where(natural<=0.,blank,np.where(soft,blank-charge[-1]/np.maximum(1.e-20,natural),0.))
        eon=FS*curves.turn_energy("on",mag,25.,block)/np.interp(25.,d["energy_T_C"],d["temp_on"])
        eoff=FS*curves.turn_energy("off",mag,25.,VDC)/np.interp(25.,d["energy_T_C"],d["temp_off"])
        corr=FS*blank*(mag**2)[:,:,None]*np.stack([.008*np.interp(mag,d["rds_I_A"],row) for row in d["rds_normalized"]],axis=-1)
        drop=FS*(diode_time*mag)[:,:,None]*np.stack([np.interp(mag,d["diode_A"],row) for row in d["diode_V"]],axis=-1)
        for leg in (0,1):
            high=(edge==0)!=(leg==1)
            inc=2*leg+int(not high);out=2*leg+int(high)
            on[:,:,inc]+=eon;off[:,:,out]+=eoff;conduction[:,:,inc]-=corr
            diode[:,:,inc]+=drop*soft[:,:,None];diode[:,:,out]+=drop*(~soft)[:,:,None]
    temp,chips=solve_thermal(conduction,diode,on,off,d["rds_T_C"],d["diode_T_C"].astype(float),
        d["energy_T_C"],d["temp_on"],d["temp_off"],d["foster_K_W"],d["foster_s"],300.)
    return CELLS*((rms**2)@R_WIND+chips.sum(axis=(1,2)))/1000.,temp


def verify(tags,output="r5_batch_bridge_validation.csv"):
    import pandas as pd
    from inputs import OUT
    from commutation_losses import Curves
    from requalified_normal import actual_power
    rows=[]
    for tag in tags:
        day=np.load(OUT/f"day_{tag}.npz");ref=np.load(OUT/f"device_mission_{tag}.npz")
        net=day["load"]-day["battery"];loss,t=dc_losses(net,Curves())
        dl=max(abs(loss-(actual_power(day,ref)-net.sum(1))));dt=np.max(abs(t-ref["Tj"]))
        if dl>1.e-7 or dt>1.e-7:raise ArithmeticError((tag,dl,dt))
        rows.append(dict(schedule=tag,operating_points=len(t),die_temperatures=t.size,max_loss_error_kW=dl,max_junction_error_K=dt))
    table=pd.DataFrame(rows);table.to_csv(OUT/output,index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("tags",nargs="*")
    parser.add_argument("--output",default="r5_batch_bridge_validation.csv");args=parser.parse_args()
    verify(args.tags or ["M1NativeRequest","M2NativeRequest","M3NativeRequest","M4RoutedBalanced","M4RoutedRegulatedGrid"],args.output)
