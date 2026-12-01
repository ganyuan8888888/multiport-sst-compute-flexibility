"""Allocate storage among banks at fixed site charge/discharge, verifying selection by a separate device replay."""
from shutil import copyfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from dispatch import replay_day,ETA
from electrical import flow_phi
from commutation_surrogate import LossSurface
from commutation_losses import one_day
from current_economic_recourse import storage_plan
from preventive_voltage_response import derive_floors,verify_endpoints

def select_day(method,day,price,arrival,surface,committed_battery=None):
    load=day["load"];battery=day["battery"];energy=day["energy"]
    loss=day["pg"]-(load-battery).sum(1)
    admitted=method.startswith("M4")
    floors,heat=(derive_floors(day,arrival) if admitted else (np.zeros_like(load),None))
    floor=43. if admitted else 28.
    def score(b):
        phases=np.asarray([flow_phi(p*1000.) for p in load-b])
        dissipated,temperature,damage,outside=surface.mission(phases)
        if outside.any():raise ArithmeticError("Thermal optimization used a point outside its calibrated domain")
        return damage,temperature,np.max(abs(load-b)),dissipated
    base_damage,base_t,base_peak,_=score(battery)
    predict=lambda d:float(d.sum()/base_damage.sum()+d.max()/base_damage.max())
    options=[("issued",battery,energy,base_damage,base_t,base_peak)]
    def proposal(tag,cap,weights):
        sol,msg=storage_plan(load,price,day,loss,cap,"current",floors,keep_totals=True,
                             min_bank_kWh=floor,thermal_weights=weights,committed_battery=committed_battery)
        if sol is None:raise ArithmeticError(tag+": "+str(msg))
        b,e=sol[:2]
        for s in (-1,1):
            if not np.allclose(np.maximum(s*b,0).sum(1),np.maximum(s*battery,0).sum(1),atol=2e-6,rtol=0):
                raise ArithmeticError("Bank redistribution altered the site contract")
        d,t,peak,_=score(b)
        options.append((tag,b,e,d,t,peak))
    proposal("minimax current",450.,None)
    cap=options[-1][-1]+1.e-5
    proposal("minimax plus terminal variation",cap,np.ones((len(load)-1,3)))
    recent=options[-1][4][:-1,1:]-38.
    proposal("minimax plus temperature-weighted variation",cap,1.+recent/np.maximum(recent.mean(axis=0),.01))
    # The minimax optimum for terminal kW is a hard envelope for the second-stage candidates.
    admissible=[v for v in options if v[-1]<=cap+2e-6]
    chosen=min(admissible,key=lambda a:(predict(a[3]),a[4].max(),a[0]))
    ledger=[dict(method=method,candidate=label,selected=label==chosen[0],peak_dc_A=peak/0.8,
                 surrogate_damage_total=d.sum(),surrogate_damage_worst=d.max(),surrogate_peak_C=temp.max(),
                 normalized_damage_objective=predict(d)) for label,b,e,d,temp,peak in options]
    return chosen,ledger,heat

def run():
    surface=LossSurface()
    inp=np.load(OUT/"day_input.npz");rows=[];outcomes=[]
    for method in ("M3","M4ramp14"):
        name=method[:2]+"thermalAllocation";day=dict(np.load(OUT/f"day_{method}.npz"))
        chosen,ledger,heat=select_day(method,day,inp["price"],inp["inference"],surface)
        rows.extend(ledger);copyfile(OUT/f"assign_{method}.npz",OUT/f"assign_{name}.npz")
        plan=np.load(OUT/f"assign_{name}.npz")["plan"]
        # Re-issue Q after bank redistribution using the original AC solver.
        new=replay_day(method[:2],plan,(chosen[1],chosen[2]),destination=OUT/f"day_{name}.npz")
        if any(not np.array_equal(day[k],new[k]) for k in ("seats","saved","pending","load")):
            raise ArithmeticError("The fixed task service changed")
        if heat is not None:
            cert=verify_endpoints(new,inp["inference"],chosen[1],chosen[2],heat)
            if (cert.decay_bound_s.min()<6. or cert.peak_junction_bound_C.max()>88. or
                    min(cert.recovery_slack.min(),cert.winding_headroom_A.min(),cert.phase_headroom_rad.min())< -1e-7):
                raise ArithmeticError("Thermal dispatch did not certify")
            cert.to_csv(OUT/"thermal_allocation_certificate.csv",index=False)
        one_day(name)
        for policy,work in ((method,day),(name,new)):
            chip=np.load(OUT/f"device_mission_{policy}.npz")
            damage=chip["damage_index"]
            outcomes.append(dict(policy=policy,source=method,peak_dc_A=np.max(abs(work["load"]-work["battery"]))/0.8,
                peak_winding_A=np.max(work["rms"]),Tmax_C=chip["Tj"].max(),damage_total=damage.sum(),
                damage_worst=damage.max(),cost_excluding_standby_USD=work["fees"].sum(),
                min_decay=np.min(work["alpha"]),ramp95_kW=np.percentile(abs(np.diff(work["pg"])),95)))
        print(method,chosen[0],outcomes[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/"thermal_allocation_candidates.csv",index=False)
    pd.DataFrame(outcomes).to_csv(OUT/"thermal_allocation_independent_outcomes.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(1):run()
