"""Refine M4's bank dispatch with frozen jobs, budgets, hardware and benchmark policies.

Use separate on-disk outputs for design and independent replay. No comparator value
enters the optimizer. Every candidate is limited by the incumbent's purchase plus
throughput budget, its actual import variation, and the N-1 predecessor.
"""
from pathlib import Path
from time import perf_counter
from shutil import copyfile
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT, DT
from electrical import flow_phi
from commutation_losses import one_day
from commutation_surrogate import LossSurface
from current_economic_recourse import storage_plan
from preventive_voltage_response import derive_floors, verify_endpoints
from dispatch import replay_day
from requalified_normal import CASES, actual_power

SOURCE = CASES["M4"]
POLICY = "M4coupledReserve"


def design(day=None,chip=None,inputs=None,save=True,deployed=False,surface=None,fallback_search=True):
    if day is None:
        day = dict(np.load(OUT / f"day_{SOURCE}.npz"))
        chip = np.load(OUT / f"device_mission_{SOURCE}.npz")
        inputs = np.load(OUT / "day_input.npz")
    price, jobs = inputs["price"], inputs["inference"]
    battery = day["battery"]
    metered = actual_power(day, chip)
    loss = metered - (day["load"] - battery).sum(axis=1)
    old = dict(day, pg=metered)
    floor, _ = derive_floors(day, jobs)
    cash = np.dot(price, metered) * DT / 1000 + .012 * DT * abs(battery).sum()
    p95 = np.percentile(abs(np.diff(metered)), 95)
    if surface is None:surface=LossSurface()
    def evaluate(bat, energy):
        net = day["load"] - bat
        phases = np.asarray([flow_phi(row * 1000.) for row in net])
        chips, temp, wear, outside = surface.mission(phases)
        if outside.any():
            raise ArithmeticError("Out-of-domain semiconductor prediction")
        return abs(net).max(), temp.max(), wear.sum(), wear.max()

    base_peak, base_t, base_d, base_w = evaluate(battery, day["energy"])
    # A uniform adjacent-step cap controls the largest step as well as the P95.
    steps = abs(np.diff(metered))
    contracts = (("original", steps.max(), p95),
                 ("half_fast", steps.max() / 2, p95 / 2),
                 ("middle_peak", .625*steps.max(), p95/32),
                 ("three_quarter_peak", .75*steps.max(), p95/32),
                 ("seven_eighths_peak", .875*steps.max(), p95/32),
                 ("quarter_fast", steps.max() / 4, p95 / 4),
                 ("eighth_fast", steps.max() / 8, p95 / 8))
    if deployed:
        # The operating contract is fixed during algorithm development. Re-solve
        # both continuous stages for every new load and its thermal history.
        contracts=[row for row in contracts if row[0]=="seven_eighths_peak"]
    choices = []
    ledger = []
    def record(name, command, energy, elapsed, proxy, cap, ordinary, score=None):
        peak, temp, total, worst = evaluate(command, energy) if score is None else score
        item = dict(candidate=name, status="feasible", design_s=elapsed,
                    max_step_contract_kW=cap, ordinary_step_contract_kW=ordinary,
                    fixed_loss_purchase_throughput_USD=proxy, peak_dc_A=peak/.8,
                    surrogate_max_C=temp, surrogate_total_damage=total,
                    surrogate_worst_damage=worst)
        ledger.append(item)
        # Different predictions have separate dimensions. Relative change in
        # thermal rise above coolant protects small temperature differences.
        if (peak <= base_peak+1e-7 and temp <= base_t+1e-6 and
                total <= base_d+1e-10 and worst <= base_w+1e-10):
            choices.append((item,command.copy(),energy.copy()))
        print(name,round(peak/.8,3),round(temp,5),round(total,8),flush=True)
    record("incumbent", battery, day["energy"], 0., cash, steps.max(), p95,(base_peak,base_t,base_d,base_w))
    start = perf_counter()
    for label, cap, ordinary in contracts:
        begin = perf_counter()
        settings = dict(cash_limit=cash+1e-6, max_grid_step=cap, ordinary_grid_step=ordinary)
        current, why = storage_plan(day["load"], price, old, loss, base_peak+1e-6, "current",
                                    floor, **settings)
        if current is None:
            ledger.append(dict(candidate=label,status=why))
            continue
        b,e,proxy,_=current
        record(label+" current", b,e,perf_counter()-begin,proxy,cap,ordinary)
        envelope=abs(day["load"]-b).max()
        for relaxation in ((0.,) if deployed else (0., .5)):
            # Relax only within the incumbent peak, then suppress time variation
            # weighted by the inherited port temperature.
            limit=envelope + relaxation*(base_peak-envelope) + 1e-6
            thermal=chip["Tj"][:-1,1:].max(axis=2)-38.
            weights=1.+thermal/np.maximum(thermal.mean(axis=0),.01)
            v, why=storage_plan(day["load"],price,old,loss,limit,"current",floor,
                                thermal_weights=weights,**settings)
            if v is None:
                ledger.append(dict(candidate=f"{label} thermal {relaxation}",status=why))
                continue
            b,e,proxy,_=v
            record(f"{label} thermal {relaxation}",b,e,perf_counter()-begin,proxy,cap,ordinary)
    # Select on the M4 development model only. Keep the incumbent if all
    # proposed actions violate the incumbent thermal or current envelope.
    selected=min(choices,key=lambda x:(x[0]["peak_dc_A"],x[0]["surrogate_total_damage"],
                                        x[0]["fixed_loss_purchase_throughput_USD"]))
    item,b,e=selected
    if deployed and fallback_search and item["candidate"]=="incumbent":
        # Keep the broader physical search as a fallback when the fixed contract
        # fails the online current, temperature or damage guards.
        return design(day,chip,inputs,save=save,deployed=False,surface=surface)
    for row in ledger: row["selected"]=row["candidate"]==item["candidate"]
    d=pd.DataFrame(ledger);d["total_design_s"]=perf_counter()-start
    if save:
        d.to_csv(OUT/"m4_coupled_dispatch_search.csv",index=False)
        np.savez_compressed(OUT/"m4_coupled_dispatch.npz",battery=b,energy=e)
    print("Selected",item,flush=True)
    return b,e,d


def regulate_voltage(power,proposed,bg,node):
    from network import sweep
    from feeder_voltage_experiment import saturation
    base=saturation(power,proposed,bg,node,1.04)
    v0,line0,_=sweep(bg,power,base,node)
    low=saturation(power,np.full(len(base),-1600.),bg,node,1.04)
    high=saturation(power,np.full(len(base),1600.),bg,node,1.04)
    for _ in range(32):
        trial=(low+high)/2
        v=sweep(bg,power,trial,node)[0][:,1:]
        need=(1-v.min(axis=1))>(v.max(axis=1)-1)
        low=np.where(need,trial,low);high=np.where(need,high,trial)
    target=(low+high)/2
    a=np.zeros(len(base));b=np.ones(len(base))
    floor=v0[:,1:].min(); ceiling=abs(v0[:,1:]-1).max(); max_line=line0.max()
    for _ in range(27):
        mid=(a+b)/2
        q=base+mid*(target-base)
        v,line,_=sweep(bg,power,q,node)
        ok=(line.max(axis=1)<=max_line+1e-8)&(v[:,1:].min(axis=1)>=floor-1e-10)
        ok &= (abs(v[:,1:]-1).max(axis=1)<=ceiling+1e-10)
        a=np.where(ok,mid,a);b=np.where(ok,b,mid)
    return base+a*(target-base)


def issue():
    inputs=np.load(OUT/"day_input.npz")
    old=dict(np.load(OUT/f"day_{SOURCE}.npz"))
    commands=np.load(OUT/"m4_coupled_dispatch.npz")
    b,e=commands["battery"],commands["energy"]
    copyfile(OUT/f"assign_{SOURCE}.npz",OUT/f"assign_{POLICY}.npz")
    plan=np.load(OUT/f"assign_{POLICY}.npz")["plan"]
    day=replay_day("M4",plan,(b,e),destination=OUT/f"day_{POLICY}.npz")
    for key in ("seats","saved","pending","load","migration","delay"):
        np.testing.assert_array_equal(old[key],day[key])
    _,heat=derive_floors(day,inputs["inference"])
    proof=verify_endpoints(day,inputs["inference"],b,e,heat)
    valid=(proof.decay_bound_s.min()>=6. and proof.peak_junction_bound_C.max()<=88.
           and min(proof.recovery_slack.min(),proof.winding_headroom_A.min(),proof.phase_headroom_rad.min())>=-1.e-8)
    if not valid:raise ArithmeticError("M4 predecessor or electrical certificate failed")
    proof.to_csv(OUT/"m4_coupled_endpoint_checks.csv",index=False)
    one_day(POLICY)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",nargs="?",default="all",choices=("all","design","issue","check-dispatch"))
    stage=ap.parse_args().stage
    with threadpool_limits(1):
        if stage=="check-dispatch":
            b,e,ledger=design(save=False,deployed=True)
            reference=np.load(OUT/"m4_coupled_dispatch.npz")
            mismatch=max(abs(b-reference["battery"]).max(),abs(e-reference["energy"]).max())
            if mismatch>1e-7:raise ArithmeticError("Fixed operating contract does not reproduce the issued banks")
            ledger["max_issued_action_difference"]=mismatch
            ledger.to_csv(OUT/"m4_online_contract_check.csv",index=False)
        if stage in ("design","all"):design()
        if stage in ("issue","all"):issue()
