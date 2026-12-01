"""Price and contingency-aware M4 battery issue, with a two-hour causal demand update."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from checkpoints import read_plan
from commutation_losses import Curves
from current_economic_recourse import storage_plan
from dispatch import assignment,base,energy_dispatch
from r5_batch_bridge import dc_losses
from historical_daily_optimization import task_state
from inputs import DT,OUT
from m4_dispatch_refinement import SOURCE,regulate_voltage
from m4_prefault_starts import pack
from network import background,select_node
from preventive_voltage_response import derive_floors,verify_endpoints
from r5_deadline_dispatch import handoff
from r5_request_load import metered_cases
from r5_routed_dispatch import common_standing,issue,settle,standby
from standby_gang_predecessor import SLOTS

UPDATE=24
VARIANTS={"price":"M4RoutedPrice","thermal":"M4RoutedThermal","preventive":"M4RoutedPreventive",
          "tariff":"M4RoutedTariff","junction":"M4RoutedJunction","voltage":"M4RoutedVoltage",
          "joint":"M4RoutedJoint","joint_grid":"M4RoutedJointGrid",
          "regulated":"M4RoutedRegulated","regulated_grid":"M4RoutedRegulatedGrid",
          "joint_service":"M4RoutedService","joint_reserve":"M4RoutedReserve",
          "joint_balanced":"M4RoutedBalanced","joint_protected":"M4RoutedProtected",
          "joint_commutation":"M4Commutation","joint_secure":"M4SecureCommutation",
          "joint_market":"M4RoutedMarket","joint_continuity":"M4RoutedContinuity",
          "regulated_cash_guard":"M4GuardedCash","regulated_service_guard":"M4GuardedService",
          "regulated_reconcile":"M4TariffReconciled","regulated_sized":"M4SizedVoltage",
          "regulated_sized_cash":"M4SizedCash","regulated_sized_tariff":"M4SizedTariff"}

CONTROL={"joint":"junction","joint_grid":"voltage","regulated":"tariff","regulated_grid":"voltage",
         "joint_service":"service","joint_reserve":"reserve","joint_balanced":"balanced",
         "joint_protected":"protected","joint_commutation":"commutation","joint_secure":"secure",
         "joint_market":"market","joint_continuity":"continuity",
         "regulated_cash_guard":"cash_guard","regulated_service_guard":"service_guard","regulated_reconcile":"reconcile_guard",
         "regulated_sized":"voltage","regulated_sized_cash":"cash_guard","regulated_sized_tariff":"tariff"}
ADMITTED={"regulated_admitted_grid":("M4FirmAdmittedGrid","voltage"),
          "regulated_admitted_cash":("M4FirmAdmittedCash","cash_guard"),
          "regulated_admitted_tariff":("M4FirmAdmittedTariff","tariff"),
          "regulated_admitted_sized":("M4FirmAdmittedSized","voltage"),
          "regulated_admitted_sized_tariff":("M4FirmAdmittedSizedTariff","tariff"),
          "regulated_witness_grid":("M4FirmWitnessGrid","voltage"),
          "regulated_witness_tariff":("M4FirmWitnessTariff","tariff"),
          "regulated_witness_sized":("M4FirmWitnessSized","voltage"),
          "regulated_witness_sized_tariff":("M4FirmWitnessSizedTariff","tariff"),
          "regulated_peak_blocks":("M4PeakBlocks","price_blocks"),
          "regulated_peak_blocks_voltage":("M4PeakBlocksVoltage","voltage_blocks"),
          "regulated_peak_blocks_sized":("M4PeakBlocksSized","price_blocks"),
          "regulated_peak_blocks_sized_voltage":("M4PeakBlocksSizedVoltage","voltage_blocks"),
          "regulated_operating_band":("M4OperatingBand","operating_band"),
          "regulated_operating_band_sized":("M4OperatingBandSized","operating_band"),
          "regulated_witness_band":("M4FirmWitnessBand","operating_band"),
          "regulated_witness_band_sized":("M4FirmWitnessBandSized","operating_band"),
          "regulated_commutation_floor":("M4HotLossFloor","commutation_floor"),
          "regulated_commutation_floor_sized":("M4HotLossFloorSized","commutation_floor"),
          "regulated_resolved_floor":("M4ResolvedLossFloor","resolved_floor"),
          "regulated_resolved_floor_sized":("M4ResolvedLossFloorSized","resolved_floor"),
          "regulated_heat_sharing":("M4HeatSharing","heat_sharing"),
          "regulated_heat_sharing_sized":("M4HeatSharingSized","heat_sharing"),
          "regulated_heat_floor_sized":("M4HeatFloorSized","heat_floor"),
          "regulated_heat_grid_sized":("M4HeatGridSized","heat_grid"),
          "regulated_witness_heat_sized":("M4FirmWitnessHeatSized","heat_sharing"),
          "regulated_witness_heat_floor":("M4FirmWitnessHeatFloor","heat_floor"),
          "regulated_witness_heat_floor_sized":("M4FirmWitnessHeatFloorSized","heat_floor"),
          "regulated_witness_resolved_sized":("M4FirmWitnessResolvedSized","resolved_floor"),
          "regulated_witness_floor_sized":("M4FirmWitnessFloorSized","commutation_floor"),
          "regulated_witness_floor":("M4FirmWitnessFloor","commutation_floor"),
          "regulated_witness_floor_efficient":("M4FirmEfficientFloor","commutation_floor"),
          "regulated_witness_resolved_efficient":("M4FirmEfficientResolved","resolved_floor"),
          "regulated_witness_grid_efficient":("M4FirmEfficientGrid","voltage"),
          "regulated_witness_voltage_efficient":("M4FirmFeederEfficient","feeder_floor"),
          "regulated_witness_voltage_lighter":("M4FirmFeederSized","feeder_floor"),
          "regulated_witness_voltage_two":("M4FirmFeederTiered","feeder_floor"),
          "regulated_witness_resolved_two":("M4FirmResolvedTiered","resolved_floor"),
          "regulated_witness_local_efficient":("M4VoltageExchange","exchange_floor"),
          "regulated_witness_local_two":("M4TieredVoltageExchange","exchange_floor"),
          "regulated_witness_local_lighter":("M4SizedVoltageExchange","exchange_floor")}
VARIANTS.update({key:value[0] for key,value in ADMITTED.items()})
CONTROL.update({key:value[1] for key,value in ADMITTED.items()})
SIZED={"regulated_sized","regulated_sized_cash","regulated_sized_tariff","regulated_admitted_sized","regulated_admitted_sized_tariff"}
FEEDBACK={"regulated","regulated_grid","joint_service","joint_reserve","joint_balanced","joint_protected","joint_commutation","joint_secure","joint_market","joint_continuity","regulated_cash_guard","regulated_service_guard","regulated_reconcile"}|SIZED


SIZED.update({"regulated_witness_sized","regulated_witness_sized_tariff",
              "regulated_peak_blocks_sized","regulated_peak_blocks_sized_voltage",
              "regulated_operating_band_sized","regulated_witness_band_sized",
              "regulated_commutation_floor_sized","regulated_resolved_floor_sized",
              "regulated_heat_sharing_sized","regulated_heat_floor_sized","regulated_heat_grid_sized",
              "regulated_witness_heat_sized","regulated_witness_heat_floor_sized","regulated_witness_resolved_sized",
              "regulated_witness_floor_sized"})
EFFICIENT={"regulated_witness_floor_efficient","regulated_witness_resolved_efficient","regulated_witness_grid_efficient"}
EFFICIENT.update({"regulated_witness_voltage_efficient","regulated_witness_local_efficient"})
TIERED={"regulated_witness_voltage_two","regulated_witness_resolved_two","regulated_witness_local_two"}
SIZED.update(EFFICIENT|TIERED|{"regulated_witness_voltage_lighter","regulated_witness_local_lighter"})
FEEDBACK.update(ADMITTED)


def pool_policy(variant):
    if variant in TIERED:return "two_heavy"
    return "one_active" if variant in EFFICIENT else "lighter_class"


def placement(inputs,folder,improve_jobs=False,warm=False):
    jobs,ctx,_,active=inputs
    with np.load(OUT/f"assign_{SOURCE}.npz") as data:seed=data["plan"]
    if warm:
        from r5_placement_seed import refine_seed
        seed=refine_seed(seed,inputs)
    p=assignment("M4",output_file=Path(folder)/"jobs.npz",budget_s=24.,starting_plan=seed,
        price_override=ctx["price"],movable_jobs=set(range(len(jobs))),certify_lp="witness" if warm else True)
    with np.load(Path(folder)/"jobs.npz") as archive:
        gap=float(archive["solver_gap"]);bound=float(archive["solver_bound"]);objective=float(archive["objective"])
    if not np.isfinite(gap) or gap>.014+1e-9:
        if not warm:return placement(inputs,folder,improve_jobs,True)
        raise ArithmeticError("The training master did not certify the required optimality gap")
    st,_=task_state(p,inputs)
    # A feasible zero-bank reference for earlier jobs; all scheduled fault windows stay locked.
    st["battery"]=np.zeros_like(st["load"])
    early=pack(jobs,p,st,ctx["inference"],ctx["price"],active,"bill",protected=SLOTS,check_recovery=True)
    if improve_jobs:
        from r5_joint_placement import improve
        early=improve(early,inputs)
    state,fee=task_state(early,inputs)
    state.update(master_gap=gap,master_bound=bound,master_objective=objective)
    delta,_=handoff(early,read_plan(SOURCE))
    return early,state,delta,fee


def dc_data(load,bank,curves):
    return dc_losses(load-bank,curves)


def planned_duty(observed):
    # Before any traffic is observed only the announced alternating workload classes and
    # the router's preferential hardware are known. After the first complete class pair,
    # use the observed template for the remaining service day. Keep committed slots fixed.
    duty=np.zeros((288,3))
    duty[:,1]=np.where(np.arange(288)%24<12,1.,.5)
    if observed is not None:
        if np.shape(observed)!=(UPDATE,3):raise ValueError("Only the completed two hours may enter the forecast")
        duty[:UPDATE]=observed
        duty[UPDATE:]=np.tile(observed,(11,1))
    return duty


def plan_banks(state,delta,ctx,active,variant,observed,previous,curves,floors,participation=None,continuous_solver=None):
    seats=ctx["inference"];price=ctx["price"];bg=background()
    duty=planned_duty(observed)
    if participation is not None and observed is not None:
        duty*=participation
    load=state["load"]+delta*active+.86*seats*active*(duty-1)
    seed,energy=energy_dispatch(load,price,"M4",survivor_floor=floors,min_bank_kWh=43.5)
    loss,_=dc_data(load,seed,curves)
    grid=(load-seed).sum(1)+loss
    frozen=None if previous is None else previous[:UPDATE]
    diff=abs(np.diff(grid))
    # High-impact transitions get six ordinary grid-program changes; fewer than
    # five percent of the day's intervals. Energy and peak guards remain active.
    windows=np.argsort(-diff,kind="stable")[:6]
    if previous is not None:
        windows=np.unique(np.r_[UPDATE-1,windows[windows>=UPDATE]])
    # Prefix grid differences are fixed outcomes from a forecast issued earlier.
    # During the update they remain represented by their originally contracted import.
    old=dict(pg=grid)
    if len(windows)>14:raise ValueError("Too many step windows")
    options=dict(min_bank_kWh=43.5,ordinary_grid_step=.015,step_windows=windows,committed_battery=frozen,
                 continuous_solver=continuous_solver)
    # Highest-load network intervals and the run-up to *each* declared contingency.
    risk=np.full(len(load),False)
    for s in SLOTS:risk[s-3:s+1]=True
    risk|=bg>=np.quantile(bg,.90)
    if variant=="preventive":
        risk[:UPDATE]=False
        options.update(weak_slots=risk,weak_limit=np.full(len(load),load.sum(1).mean()))
    cap=abs(load-seed).max()
    if frozen is not None:
        cap=max(cap,abs(load[:UPDATE]-frozen).max()+1.e-7)
    commutation=variant in ("commutation","secure")
    balanced=variant in ("balanced","protected") or commutation
    market=variant in ("market","continuity")
    service_contract=variant in ("service","reserve") or balanced or market
    heat_control=variant in ("heat_sharing","heat_floor","heat_grid")
    feeder_service=variant=="feeder_floor"
    floor_control=variant in ("commutation_floor","resolved_floor","heat_floor") or feeder_service
    blocks=variant in ("price_blocks","voltage_blocks","operating_band","heat_sharing","heat_grid") or floor_control
    shaped=variant in ("tariff","junction","voltage") or service_contract or blocks
    if shaped:
        # Price changes are hourly. An unconstrained tariff solve estimates which
        # hourly blocks actually need a change in import. Average across each block
        # before choosing switch times, so a solver tie within an hour is immaterial.
        cap=min(cap,1.45*load.mean())
        if frozen is not None:cap=max(cap,abs(load[:UPDATE]-frozen).max()+1e-7)
        if service_contract:
            # The hardware limits adjacent changes and total bank energy. The
            # previous controller's accidental daily variation cap is not a
            # feeder constraint and may exclude physically deliverable P–Q service.
            options["variation_budget"]=np.inf
        relaxed,err=storage_plan(load,price,old,loss,cap,"cash",floors,min_bank_kWh=43.5,
                                 ramp_contract=False,committed_battery=frozen,variation_budget=options.get("variation_budget"),
                                 continuous_solver=continuous_solver)
        if relaxed is None:return None,err
        target=relaxed[3].reshape(24,12).mean(1)
        edges=(np.argsort(-abs(np.diff(target)),kind="stable")[:10]+1)*12-1
        if variant in ("junction","voltage","reserve","protected","secure","continuity"):
            # Highest predicted prerecovery primary power among the declared
            # outages. The failure identity is still unknown at dispatch.
            priority=sorted(SLOTS,key=lambda s:-np.mean(relaxed[3][s-2:s+1]))[:2]
            risk=np.zeros(288,bool)
            for s in priority:risk[s-2:s+1]=True
            if variant=="voltage":
                h=int(np.argmax(bg));risk[max(0,h-1):h+2]=True
            starts=np.flatnonzero(np.diff(risk.astype(int))!=0)
            if len(starts)>6:raise ArithmeticError("Invalid protection windows")
            edges=np.r_[starts,[x for x in edges if x not in starts][:12-len(starts)]].astype(int)
            options.update(weak_slots=risk,weak_limit=np.full(288,load.sum(1).mean()+.025*load.sum(1).mean()))
        if blocks:
            from r5_tariff_blocks import breakpoints
            first=0 if frozen is None else len(frozen)//12
            edges=breakpoints(target,first,5)*12-1
            if variant=="operating_band" or floor_control:
                from r5_tariff_blocks import operating_envelope
                lower,upper=operating_envelope(load,curves)
                if floor_control:
                    # High-power points keep their own winding and energy constraints.
                    # Permit short excursions below the hourly floor only up to the
                    # forecast's within-hour RMS variation in the resolved controller.
                    variation=load.sum(1).reshape(24,12)
                    if variant=="resolved_floor":lower-=np.sqrt(np.mean((variation-variation.mean(1,keepdims=True))**2))
                    upper=np.inf
                if feeder_service:
                    from r5_tariff_blocks import feeder_floor
                    lower=np.maximum(lower,feeder_floor(load,bg))
                options["grid_envelope"]=(lower,upper)
            if variant in ("voltage_blocks","operating_band","heat_grid") or floor_control:
                # Bid an hourly operating point at the forecast feeder maximum.
                # Retain every five-minute successor constraint during the bid.
                peak_hour=int(np.argmax(bg)//12)
                at_peak=np.arange(288)//12==peak_hour
                if frozen is not None:at_peak[:len(frozen)]=False
                if at_peak.any():
                    multiplier=1. if feeder_service else 1.025
                    options.update(weak_slots=at_peak,weak_limit=np.full(288,multiplier*load.sum(1).mean()))
                    edges=np.unique(np.r_[edges,peak_hour*12-1,(peak_hour+1)*12-1])
                    edges=edges[(edges>=0)&(edges<287)]
        if service_contract:
            # Setpoints are issued at metered tariff hours. The lowest-load
            # expensive hour bids additional Q by backing off active import.
            # Rate-of-change and the common power/current rating still apply.
            hourly_price=price.reshape(-1,12).mean(1)
            peak_hours=np.argsort(-hourly_price,kind="stable")[:2 if balanced or market else 6]
            call_hour=int(peak_hours[np.argmin(bg.reshape(-1,12).mean(1)[peak_hours])])
            island=np.zeros(288,bool);island[call_hour*12:(call_hour+1)*12]=True
            cap_q=load.sum(1).mean()-.85*100.
            limits=np.full(288,np.inf)
            if balanced:
                # Bound common primary-bridge heating, previously left free by
                # independent port-current limits. The public coupling limit
                # applies equally at all operating points of this M4 controller.
                limits[:]=1.20*load.sum(1).mean()
                options["max_grid_step"]=.25*300.
            if commutation:
                # Retain a low-load commutation envelope on each bridge. A deep
                # PCC discharge can lose soft switching and increase switch heat.
                # Derive the controller margin from the forecast operating point.
                guard=np.full(3,.82*load.mean())
                options.update(terminal_floor_kW=guard,purchase_weight=1.25)
                cap_q=guard.sum()+13.
            if "weak_limit" in options:
                limits[options["weak_slots"]]=options["weak_limit"][options["weak_slots"]]
            if market:
                # Shape the entire tariff block instead of forcing an isolated
                # low-import point. Use the common 300 kW bank rating at both ends.
                limits=np.minimum(limits,load.sum(1).mean()+.30*300.)
                options.update(max_grid_step=.36*300.,purchase_weight=1.5)
            else:
                limits[island]=np.minimum(limits[island],cap_q)
            if frozen is not None:limits[:UPDATE]=np.inf
            options.update(weak_limit=limits,weak_slots=np.isfinite(limits))
            forced=[edge for edge in (call_hour*12-1,(call_hour+1)*12-1) if 0<=edge<287]
            edges=np.array(forced+[int(i) for i in edges if i not in forced][:13-len(forced)])
        if frozen is not None:edges=np.unique(np.r_[UPDATE-1,edges[edges>=UPDATE]])
        options.update(step_windows=edges,ordinary_grid_step=.002)
    action,err=storage_plan(load,price,old,loss,cap,"cash",floors,**options)
    if action is None:return None,err
    b,e,cash,grid=action
    if variant!="price" and not market:
        # Find a low-current point on the actual bill frontier, then smooth the
        # port trajectories against the inherited junction temperatures at that site.
        budget=cash+.012*.05*DT*abs(seed).sum()
        min_current,err=storage_plan(load,price,old,loss,cap,"current",floors,cash_limit=budget,**options)
        if min_current is None:return None,err
        b,e,_,_=min_current
        _,temp=dc_data(load,b,curves)
        local_heat=temp[:-1,1:].max(axis=2)-38.
        weights=1.+local_heat/np.maximum(local_heat.mean(0),.01)
        # Do not let a tie between many LP optima create electrical or thermal cycles.
        if heat_control:
            from r5_tariff_blocks import thermal_split
            options["thermal_share"]=(thermal_split(load,curves),1.)
        on_face,err=storage_plan(load,price,old,loss,np.abs(load-b).max()+.002,"current",floors,
                                 cash_limit=budget,thermal_weights=weights,**options)
        if on_face is None:return None,err
        b,e,_,_=on_face
        if shaped:
            # The cheap initial reference omits the operating-point dependence
            # of rectifier losses. Reconcile grid ramps with the detailed loss
            # calculation while retaining the new current and cash envelopes.
            for _ in range(2):
                loss,_=dc_data(load,b,curves)
                corrected_cash=DT*np.dot(price,(load-b).sum(1)+loss)/1000.+.012*DT*abs(b).sum()
                fixed,err=storage_plan(load,price,old,loss,max(cap*.94,abs(load-b).max()+.2),
                    "current",floors,cash_limit=max(budget,corrected_cash)+.035,thermal_weights=weights,**options)
                if fixed is None:break
                b,e,_,_=fixed
    if market:
        # Minimize device loading on the cost/energy face with a modest trust
        # region. A large low-price arbitrage step otherwise moves all current
        # into one port despite ample healthy capacity on its neighbors.
        for _ in range(2):
            loss,temperature=dc_data(load,b,curves)
            real_cash=DT*np.dot(price,(load-b).sum(1)+loss)/1000+.012*DT*abs(b).sum()
            heat=temperature[:-1,1:].max(axis=2)-38.
            refined,err=storage_plan(load,price,old,loss,cap,"current",floors,
                cash_limit=real_cash+.12,thermal_weights=1.+heat/heat.mean(0),**options)
            if refined is None:break
            b,e=refined[:2]
    return (b,e,load),None


def solve(inputs,plan,state,delta,variant,observed,curves,startup=None,trace=None,participation=None,continuous_solver=None):
    ctx=inputs[1];active=inputs[3]
    t=perf_counter()
    floors,_=derive_floors(state,ctx["inference"])
    guarded=variant in ("cash_guard","service_guard","reconcile_guard")
    initial_mode="voltage" if guarded else ("commutation_floor" if variant=="exchange_floor" else variant)
    if initial_mode in ("price_blocks","voltage_blocks","operating_band","commutation_floor","resolved_floor","heat_sharing","heat_floor","heat_grid","feeder_floor"):
        from r5_tariff_blocks import startup_dispatch
        load=state["load"]+delta*active+.86*ctx["inference"]*active*(planned_duty(None)-1.)
        first,reason=startup_dispatch(load,ctx["price"],curves,floors,UPDATE,feeder_service=initial_mode=="feeder_floor")
    else:
        first,reason=plan_banks(state,delta,ctx,active,initial_mode,None,None,curves,floors)
    if first is None:return None,"initial forecast: "+reason
    t1=perf_counter()
    b0,e0=first[:2]
    if startup is not None:
        from r5_request_feedback import correct_first
        b0,e0,commands=correct_first(b0,planned_duty(None),startup,ctx["inference"],active)
    second,reason=plan_banks(state,delta,ctx,active,initial_mode,observed,b0,curves,floors,participation,continuous_solver)
    if second is None:return None,"two-hour update: "+reason
    b,e,forecast=second
    if variant=="exchange_floor":
        from r5_local_voltage import correct
        b,e=correct(forecast,b,e,ctx["price"],floors,UPDATE,curves)
    if guarded:
        from r5_secure_tariff import refine
        no_storage=forecast.sum(1)+dc_data(forecast,np.zeros_like(forecast),curves)[0]+standby("M4",{})
        b,e=refine(forecast,b,e,ctx,no_storage,floors,UPDATE,curves,select_node()[0],
                   variant.split("_")[0],trace=trace)
    if not np.allclose(b[:UPDATE],b0[:UPDATE],atol=1.e-6,rtol=0) or not np.allclose(e[:UPDATE],e0[:UPDATE],atol=1.e-6,rtol=0):
        raise ArithmeticError("An already executed storage action changed")
    return (b,e,forecast,t1-t,perf_counter()-t1,commands if startup is not None else None),None


def run(variants):
    inputs=base();routed=metered_cases()["routed"];reference=common_standing();curves=Curves()
    plans={}
    with TemporaryDirectory(dir=OUT) as temp:
        for move,warm in sorted({(v.startswith(("joint","regulated")),v.startswith("regulated_witness")) for v in variants}):
            plans[move,warm]=placement(inputs,temp,move,warm)
    rows=[]
    for variant in variants:
        tag=VARIANTS[variant]
        plan,state,delta,_=plans[variant.startswith(("joint","regulated")),variant.startswith("regulated_witness")]
        from r5_training_admission import audit
        admission=audit(state,inputs[1]["inference"])
        if not admission.accepted.all():raise ArithmeticError("Issued schedule failed training admission")
        admission.to_csv(OUT/f"r5_request_{variant}_admission.csv",index=False)
        control=CONTROL.get(variant,variant)
        from r5_request_feedback import startup_meter
        startup=startup_meter(UPDATE) if variant in FEEDBACK else None
        actual,p99=routed
        participation=None
        if variant in SIZED:
            from r5_active_pool_trials import sized_case
            actual,p99,participation=sized_case(pool_policy(variant))
        history=[]
        result,reason=solve(inputs,plan,state,delta,control,actual[:UPDATE].copy(),curves,startup,trace=history,participation=participation)
        if history:
            pd.DataFrame(history).to_csv(OUT/f"r5_request_{variant}_search.csv",index=False)
        if result is None:
            rows.append(dict(schedule=tag,status=reason));print(tag,reason,flush=True);continue
        b,e,forecast,t0,t1,commands=result
        if commands is not None:
            np.savez_compressed(OUT/f"r5_request_{variant}_startup.npz",seconds=np.arange(len(commands)),command_kW=commands,observed_duty=startup)
        # Day-ahead voltage setpoints respond to the terminal P measurement at execution.
        # Use the same AC guard and minimax controller at every actual operating point.
        native=np.zeros(len(b))
        issue("M4",tag,plan,(b,e),actual,native,delta,"sized" if variant in SIZED else "routed",
              adjust_q=True,fast_voltage=variant.startswith("regulated_witness"))
        row,slots=settle("M4",tag,reference,p99)
        day=dict(np.load(OUT/f"day_{tag}.npz"))
        _,hot=derive_floors(day,inputs[1]["inference"])
        cert=verify_endpoints(day,inputs[1]["inference"],b,e,hot)
        passed=cert.recovery_slack.min()>=0 and cert.winding_headroom_A.min()>=0 and cert.phase_headroom_rad.min()>=0 and cert.decay_bound_s.min()>=6 and cert.peak_junction_bound_C.max()<=88
        if not passed:raise ArithmeticError("Final individual uncertainty-box certificate")
        cert.to_csv(OUT/f"r5_request_{variant}_certificate.csv",index=False)
        slots.to_csv(OUT/f"r5_request_{variant}_slots.csv",index=False)
        row.update(status="replayed",first_bank_s=t0,update_bank_s=t1,peak_forecast_error_kW=abs(forecast-day["load"]).max(),
                   master_gap=state["master_gap"],master_bound=state["master_bound"],master_objective=state["master_objective"])
        rows.append(row);print(tag,*[round(row[f"metric_{i}"],5) for i in (1,2,5,6,7,8,9,11,12,13,14)],flush=True)
    df=pd.DataFrame(rows)
    path=OUT/"r5_request_bank_iterations.csv"
    if path.is_file() and set(variants)!=set(VARIANTS):
        old=pd.read_csv(path)
        df=pd.concat([old.loc[~old.schedule.isin(df.schedule)],df],ignore_index=True)
    df.to_csv(path,index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    with threadpool_limits(1):run(ap.parse_args().variants)
