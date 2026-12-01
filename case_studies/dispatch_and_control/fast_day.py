"""5-minute dispatch and 20 ms measured demand linked to nonlinear bus and thermal histories."""
import argparse
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from bus_integrator import advance_record, dop853_reference
from carrier_envelope import electrothermal_record, loss_tables
from commutation_losses import Curves, switching_cycle
from electrical import VDC
from inputs import OUT
from mission_waves import MissionWaves, SpectralAccumulator
from thermal_cycles import CycleLedger
from thermal import rainflow, relative_range


def validate():
    source = MissionWaves("M4")
    slot = 168
    loads_all, _ = source.slot(slot)
    day = source.day
    battery = day["battery"][slot]*1000.
    phi = day["phase"][slot,1:]
    init = np.r_[np.full(3,VDC),[0.]*3,day["load"][slot]*1000./VDC,battery/VDC]
    # A deterministic window from the beginning of the scheduled period.
    loads = loads_all[:24]
    exact = dop853_reference(init, loads, battery, phi, source.dt)
    tables = loss_tables()
    curves = Curves()
    rows = []
    for n in (2,4,8,16):
        state, phase, it = advance_record(init, loads, battery, phi, source.dt, n)
        pole = np.zeros((4,len(tables[-1])))
        rr, heat, ds, cur, sink = electrothermal_record(state,phase,source.dt,*tables,pole,0.,38.)
        errors = []
        for k in range(0, len(state),3):
            x = switching_cycle(curves, np.r_[0.,phase[k]], heat[k,:,None],
                                volts=np.r_[800.,state[k,:3]])
            errors.append([np.max(abs(x.rms-rr[k])),np.max(abs(x.semiconductor-ds[k,:,None])),
                           np.max(abs(x.transition_a[:,0]-cur[k]))])
        rows.append(dict(substeps=n, step_ms=source.dt*1000./n,
                         voltage_error_V=np.max(abs(state[:,:3]-exact[:,:3])),
                         load_current_error_A=np.max(abs(state[:,6:9]-exact[:,6:9])),
                         rms_event_error_A=np.max(np.asarray(errors)[:,0]),
                         device_lookup_error_W=np.max(np.asarray(errors)[:,1]),
                         edge_current_error_A=np.max(np.asarray(errors)[:,2]),
                         newton_iterations=it))
        if n==8:
            ledger = CycleLedger()
            seq = np.r_[38.,heat[:,2],heat[::-1,2]]
            for sample in np.array_split(seq,5):
                ledger.append(sample)
            c = rainflow(seq)
            ref = sum(relative_range(c[:,0],c[:,1])*c[:,2])
            if abs(ledger.finish()-ref)>1.e-15 or rows[-1]["device_lookup_error_W"]>.04:
                raise ArithmeticError(f"Thermal curve or cycle oracle failed: {rows[-1]}, {ref}")
    pd.DataFrame(rows).to_csv(OUT/"mission_fast_convergence.csv",index=False)
    return pd.DataFrame(rows)


def run(method, substeps=8, stop=288):
    source = MissionWaves(method)
    day = source.day
    tables = loss_tables()
    bands = ((.0,.25),(.25,1.5),(1.5,4.5),(4.5,10.),(10.,25.01))
    spectra = SpectralAccumulator(.02,bands)
    energies, venergy, currentenergy = [],[],[]
    samples, detail = [],{}
    ledgers = [CycleLedger() for _ in range(4)]
    for item in ledgers:
        item.append(np.array([38.]))
    pole = np.zeros((4,len(tables[-1])))
    sink = 0.
    current = np.r_[np.ones(3)*VDC, [0.]*3,day["load"][0]*1000./VDC,day["battery"][0]*1000./VDC]
    started = perf_counter()
    for t in range(stop):
        loads, (wrapped,nodes) = source.slot(t)
        phi = day["phase"][t,1:]
        battery = day["battery"][t]*1000.
        # Feedforward follows the scheduled point, while voltage, PI integral and
        # filtered PSU/BES currents remain continuous at the five-minute boundary.
        st, phases, nit = advance_record(current,loads,battery,phi,source.dt,substeps)
        current = st[-1].copy()
        rms, temp, pchip, comm, sink = electrothermal_record(st,phases,source.dt,*tables,pole,sink,38.)
        energies.append(spectra.continuous_band_energy(loads))
        venergy.append(spectra.continuous_band_energy(st[:,:3]))
        currentenergy.append(spectra.continuous_band_energy(rms))
        for j, ledger in enumerate(ledgers):
            ledger.append(temp[:,j])
        row = dict(slot=t, node_records=nodes, wrapped_records=wrapped, steps=len(st),
                   minimum_V=st[:,:3].min(), maximum_V=st[:,:3].max(), peak_winding_RMS_A=rms.max(),
                   maximum_Tj_C=temp.max(), mean_chip_dissipation_W=pchip.mean(axis=0).sum()*4.,
                   primary_chip_peak_W=pchip[:,0].max(), max_edge_A=np.max(abs(comm)),
                   proportion_edges_below_25_A=(abs(comm)<25.).mean(), nonlinear_stage_iterations=nit)
        samples.append(row)
        if t in (48,96,168,216):
            detail[f"slot{t}_Tj"] = temp
            detail[f"slot{t}_voltage"] = st[:,:3]
            detail[f"slot{t}_rms"] = rms
            detail[f"slot{t}_load"] = loads
        if (t+1)%24==0:
            print(method,t+1,round(perf_counter()-started,1),flush=True)
    damage = np.array([q.finish() for q in ledgers])
    name = method if stop==288 else f"{method}_{stop}slots"
    pd.DataFrame(samples).to_csv(OUT/f"mission_fast_{name}.csv",index=False)
    np.savez_compressed(OUT/f"mission_fast_{name}.npz",load_W2=energies, voltage_V2=venergy,
                        winding_A2=currentenergy,bands=bands,damage=damage,
                        counts=[q.hist for q in ledgers], damage_by_bin=[q.damage_by_bin for q in ledgers],
                        ranges=ledgers[0].ranges,means=ledgers[0].means,**detail)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--validate",action="store_true")
    parser.add_argument("--method",choices=["M1","M2","M3","M4","M4ramp14","M4thermalAllocation"])
    parser.add_argument("--substeps",type=int,default=8)
    parser.add_argument("--slots",type=int,default=288)
    opt=parser.parse_args()
    with threadpool_limits(1):
        if opt.validate:
            print(validate().to_string())
        if opt.method:
            run(opt.method,opt.substeps,opt.slots)
