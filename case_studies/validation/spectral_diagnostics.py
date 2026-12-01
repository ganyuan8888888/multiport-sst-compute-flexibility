"""MIMO frequency sweeps, transfer-norm separation and realizable time-domain recourse."""
import numpy as np
import pandas as pd
from scipy.signal.windows import hann
from threadpoolctl import threadpool_limits
from electrical import BusModel, R_WIND, VDC
from sampled_ports import loss_factor, positive_residual, aggregate_bound
from inputs import OUT
from mission import mission
from bus_integrator import advance_record
from carrier_envelope import electrothermal_record, loss_tables


def modal_gain(model, f):
    lam,u=np.linalg.eig(model.A)
    v=np.linalg.solve(u,model.B)
    return np.einsum("ik,kf,kj->fij",u[:3,:],1./(2j*np.pi*f[None,:]-lam[:,None]),v)


def transfer_landscape(tag="M4",prefix=""):
    d=np.load(OUT/f"day_{tag}.npz")
    fr=np.geomspace(.18,280.,123)
    array=[]
    maps=[]
    margins=[]
    for t,(p,b) in enumerate(zip(d["load"],d["battery"])):
        model=BusModel(p*1e3,b*1e3)
        h=modal_gain(model,fr)
        sing=np.linalg.svd(h[:,:,:3],compute_uv=False)
        maps.append(20.*np.log10(np.maximum(sing[:,0]*1e6,1e-14)))
        if t==int(d["alpha"].argmin()):
            array=h
        margins.append([model.nodal(f)[1] for f in fr[::3]])
    np.savez_compressed(OUT/(prefix+"multiport_frequency_landscape.npz"),freq=fr,absorption_mV_kW=abs(array)*1.e6,
                        phase_deg=np.angle(array,deg=True),hour=np.arange(288)/12,
                        peak_gain_db=np.array(maps),margin_freq=fr[::3],margin=np.array(margins))
    model=BusModel(d["load"][int(d["alpha"].argmin())]*1000.,d["battery"][int(d["alpha"].argmin())]*1000.)
    scenarios=("Balanced","Localized","Zero sum","Phase skew")
    rows=[]
    ids=np.geomspace(.5,40.,49)
    for f in ids:
        g=loss_factor(model,f,R_WIND,orders=63)
        directions=(np.ones(3)/3.,np.array([.05,.9,.05]),np.array([1.,-.65,-.35]),
                    np.array([np.exp(1j*f/4.),.35j,1.-np.exp(1j*f/4.)-.35j]))
        for name,w in zip(scenarios,directions):
            z=4e3*w
            full,agg,cap=aggregate_bound(g,z)
            power_by_winding=(abs((g[:,:3]@z).reshape(-1,4))**2).sum(axis=0)
            single=g.copy()
            single[:,4:]=0.
            floor,_=positive_residual(single,z)
            rows.append((name,f,full,agg,cap,floor,*power_by_winding))
    pd.DataFrame(rows,columns=["case","Hz","loss_W","aggregate_W","bound_W","one_storage_floor_W",
                              "primary","A","B","C"]).to_csv(OUT/(prefix+"directional_spectra.csv"),index=False)


def replay_timing():
    settings=pd.read_csv(OUT/"spectral_local_recourse.csv")
    controls=np.load(OUT/"spectral_local_controls.npz")["values"]
    elapsed=np.arange(0.,12.,.002)
    records={}
    for d,slot,measured in mission("M4"):
        if slot!=168:
            continue
        selected=settings.index[settings.slot==slot].to_numpy()
        freqs=settings.frequency_Hz.to_numpy()[selected]
        values=controls[selected]
        n=measured.shape[1]
        window=hann(n,sym=False)
        signal=np.sqrt(2.)*np.fft.rfft(measured*1000.*window,axis=1)/window.sum()
        phasors=signal[:,np.rint(freqs*n*.02).astype(int)].T
        load=d["load"][slot]*1000.
        battery=d["battery"][slot]*1000.
        model=BusModel(load,battery)
        for label,shift,comp in (("Uncontrolled",False,False),("Task timing",True,False),
                                 ("Storage",False,True),("Joint",True,True)):
            z=phasors*np.exp(-2j*np.pi*freqs[:,None]*values[:,6:9]*.08) if shift else phasors.copy()
            u=25000.*(values[:,9:12]+1j*values[:,12:15]) if comp else np.zeros_like(z)
            # Each normalized fast solution has an independent frequency-wise battery
            # envelope. A common radial tightening guarantees the combined waveform.
            if comp:
                peak=np.sqrt(2.)*abs(u).sum(axis=0)
                slew=np.sqrt(2.)*(abs(u)*2*np.pi*freqs[:,None]).sum(axis=0)
                cap=np.minimum(100000.-abs(battery),np.maximum(0.,100000.-abs(battery)))
                # This 12 s AC test uses a separate mid-SOC reservoir for every policy.
                tighten=min(1., np.min(cap/np.maximum(peak,1.e-15)),
                            np.min(4.e5/np.maximum(slew,1.e-15)))
                u*=tighten
            phase=np.exp(2j*np.pi*elapsed[:,None]*freqs)
            demand=np.sqrt(2.)*(phase@z).real
            storage=np.sqrt(2.)*(phase@u).real
            # The nonlinear reference receives continuous complex sinusoids through
            # both filters. The same base, starting state and measurement duration apply.
            def perturb(t):
                clock=np.exp(2j*np.pi*t*freqs)
                return np.sqrt(2.)*np.r_[(clock@z).real,(clock@u).real]
            from scipy.integrate import solve_ivp
            def rhs(t,state):
                return model.rhs(t,state,perturb)
            solution=solve_ivp(rhs,(elapsed[0],elapsed[-1]),model.x,t_eval=elapsed,method="DOP853",
                               atol=2.e-9,rtol=2.e-8,max_step=.008)
            if not solution.success:
                raise ArithmeticError("Joint spectral waveform replay failed.")
            state=solution.y.T
            voltage=state[:,:3]
            power=voltage*(state[:,6:9]-state[:,9:12])
            records[label+"_voltage"]=voltage
            records[label+"_active_kW"]=(power.sum(axis=1)-(load-battery).sum())/1e3
            records[label+"_storage_kW"]=storage/1e3
            records[label+"_load_kW"]=demand/1e3
            records[label+"_command_scaling"]=np.array(tighten if comp else 1.)
        break
    np.savez_compressed(OUT/"joint_timing_replay.npz",time=elapsed,**records)


if __name__=="__main__":
    with threadpool_limits(1):
        transfer_landscape()
        replay_timing()
