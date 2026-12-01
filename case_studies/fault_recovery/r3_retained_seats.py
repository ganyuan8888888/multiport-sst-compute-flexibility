"""Test the incremental compute reserve against retained, powered racks in the issued events."""
from itertools import combinations
import numpy as np
import pandas as pd
from checkpoints import normal
from dispatch import base
from rack_transfer import rack_loads,decide_fault,TransferEquipment,retention_guard,local_trajectory
from case_recovery_sections import OpenPortDynamics
from region_certificate import history,SliceState
from task_recovery import PortRecovery
from inputs import OUT
from r3_prefault_timing import TAG,FixedPromises
from r3_recovery_validation import CASES,SLOTS
from recovery import H
from network import background,sweep


class SlotMeter:
    def __init__(self,start):
        self.slot=start
        self.gross=np.zeros((H,3))
        self.used=[set() for _ in range(H)]
        self.duration=np.zeros(H)

    def interval(self,sim,begin,end,slot,healthy,transfer,extra,active,rates,missing,total):
        k=slot-self.slot
        self.duration[k]+=end-begin
        self.gross[k]=np.maximum(self.gross[k],np.where(healthy,sim.day["load"][slot]+transfer+extra,0.))
        for task in sim.tasks.values():
            self.used[k].update(seat-24 for seat in task.seats if seat>=24)


def pair_trial(sim,meter,pair,rack,day,kw_per_seat,mask):
    port=sim.failed;t=int(sim.start/300)
    source=sim.route[rack]
    extra=kw_per_seat*len(pair)
    device=TransferEquipment()
    armed=(mask>>rack)&1
    # Additional work starts at the first five-second control tick following
    # transfer. The capacitor carries only the original load during switching.
    closing=sim.rack_kw[t,port,rack]
    waveform,_=local_trajectory(device,port,closing,armed)
    retained=bool(waveform.eligible and waveform.retained and retention_guard(device,port,closing,armed,1.15))
    dyn=OpenPortDynamics(port,history(day,t))
    peak=0.;least_margin=np.inf;least_decay=np.inf;max_temp=-np.inf;min_ac=np.inf;max_branch=0.
    q_delta=0.;low_v=np.inf;high_v=0.;max_line=0.
    site=int(day["node"]);source_pu=float(day.get("feeder_source_pu",1.04));bg=background()
    for k in range(H):
        gross=meter.gross[k].copy();gross[source]+=extra
        battery=day["battery"][t+k].copy();battery[port]=0.
        net=gross-battery
        point=dyn.link.solve(1000.*net)
        least_margin=min(least_margin,point.current_margin_a)
        if point.phase_margin_rad<0:
            retained=False
        least_decay=min(least_decay,dyn.linearization(gross,battery,point))
        max_temp=max(max_temp,float(dyn.advance_temperature(point.rms_a,300.).max()))
        dc=net.sum()+point.losses_w.sum()/1000.
        request=day["q"][t+k];q=float(request)
        for _ in range(24):
            v,amps,_=sweep(bg[t+k],dc,q,site,vsub=source_pu)
            capacity=1250.*v[0,site-1]
            limit=np.sqrt(max(0.,capacity**2-dc**2))
            updated=float(np.clip(request,-limit,limit))
            if abs(updated-q)<1e-8:
                break
            q=updated
        else:
            raise ArithmeticError("Postfault reactive dispatch did not converge")
        min_ac=min(min_ac,capacity-np.hypot(dc,q))
        q_delta=max(q_delta,abs(q-request));low_v=min(low_v,v.min());high_v=max(high_v,v.max());max_line=max(max_line,amps.max())
        max_branch=max(max_branch,float(net.max()))
        peak=max(peak,(sim.rack_kw[t+k,port,rack]+extra)*1000/device.restart_threshold)
    valid=(retained and not any(set(pair)&used for used in meter.used) and
           peak<=device.alternate_contact_rating and least_margin>=0 and min_ac>=-1e-7 and
           .95<=low_v and high_v<=1.05 and max_line<=300. and (300.-5.)*len(pair)>=300. and
           max_branch<=SliceState.terminal_kw_limit and least_decay>=SliceState.minimum_decay and max_temp<=SliceState.temperature_limit)
    return dict(seats=",".join(map(str,pair)),rack=rack,alternate_source=source+1,fixed_battery=True,
                added_kW=extra,added_kWh_at_full_load=extra*H/12.,current_margin_A=least_margin,
                min_decay_per_s=least_decay,peak_Tj_C=max_temp,peak_supply_kW=max_branch,
                alternate_current_A=peak,afe_margin_kVA=min_ac,peak_Q_adjustment_kvar=q_delta,
                min_bus_pu=low_v,max_bus_pu=high_v,peak_line_A=max_line,activation_delay_s=5.,
                retained=retained,verified=bool(valid))


def run():
    designs=pd.read_csv(OUT/"r3_20_reserve_designs.csv")
    max_seats=designs.groupby("failed_port").extra_healthy_seats.max()
    if max_seats.isna().any():
        raise ArithmeticError("Reserve design is missing")
    # Count only server IDs outside both healthy ports; the snapshot already uses both.
    new=normal(TAG,save=False);old=normal(CASES["M4"],save=False)
    foundation=rack_loads(TAG);day=foundation[3]
    masks=pd.read_csv(OUT/"issued_budget_cases.csv").query("method=='M4' and budget==9").set_index(["fault_slot","failed_port"])
    kw_per_seat=max(max(base()[3]),5.8)
    results=[]
    for t in SLOTS:
        for port in range(3):
            size=int(max_seats.loc[port+1])
            row=masks.loc[t,port+1];mask=tuple(int(row["mask_"+c]) for c in "ABC")
            _,route,wires,_,_=decide_fault("M4",t,port,foundation,override=mask)
            meter=SlotMeter(t)
            fixed=FixedPromises(old[2],new[2],300.*t)
            sim=PortRecovery(TAG,port,t,H,(new[0],new[1],fixed),wiring=(route,wires,foundation[0]),
                             recorder=meter,checkpoint_reservation={})
            available=[]
            for tick in range(t,t+H):
                free,pending,_=sim.available(300*tick,commit=False)
                available.append({seat-24 for pool in free.values() for seat in pool if seat>=24 and
                                  wires[(seat-24)//6].retained and seat-24 not in sim.failed_allocations[tick]})
            common=set.intersection(*available)
            outcome,_=sim.run()
            if not outcome["all_restored"] or outcome["healthy_due_shortfall_server_s"]>1e-6 or not np.allclose(meter.duration,300.):
                raise ArithmeticError("Missing issued service or unobserved part of outage")
            # The discrete work unit is a server-slot. Two distinct seats are
            # reserved per unit, following snapshot()'s conservative conversion.
            # Require colocation and the same server identities over all six slots.
            possible=sorted({x//6 for x in common},key=lambda rack:(max(foundation[0][t:t+H,port,rack]),rack))
            picked=None
            for rack in possible if size else ():
                group=sorted(s for s in common if s//6==rack)
                candidates=combinations(group,size)
                for pair in candidates:
                    if any(set(pair)&usage for usage in meter.used):
                        continue
                    picked=pair_trial(sim,meter,pair,rack,day,kw_per_seat,mask[port])
                    # Electrical conditions are identical for seats of the same rack.
                    break
                if picked and picked["verified"]:
                    break
            if size==0:
                picked=dict(verified=True,added_kW=0.,added_kWh_at_full_load=0.,seats="")
            results.append(dict(slot=t,failed_port=port+1,needed_seats=size,continuously_free_seats=len(common),
                                **(picked if picked else dict(verified=False,seats=""))))
    pd.DataFrame(results).to_csv(OUT/"r3_retained_seat_checks.csv",index=False)


if __name__=="__main__":
    run()
