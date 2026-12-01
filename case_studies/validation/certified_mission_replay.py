"""Deploy the certified union solution to the same closed-loop hardware and service-recovery trials."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from dispatch import replay_day
from commutation_losses import one_day
from planned_metric_trials import normal_power
from mission_domain_trials import fault_missions
from method_fast_replay import run as fast
from paired_parameter_trials import method_trials

NAME="M4cert"
def admission():
    choice=np.load(OUT/"admitted_jobs_union.npz");base=np.load(OUT/"day_M4.npz")
    report=pd.read_csv(OUT/"certified_union_master.csv").iloc[0]
    np.savez_compressed(OUT/f"assign_{NAME}.npz",plan=choice["plan"],objective=report.objective,
                        solver_bound=report["bound"],solver_gap=report.gap,seconds=report.solver_seconds)
    d=replay_day("M4",choice["plan"],(base["battery"],base["energy"]),choice["q_kvar"],OUT/f"day_{NAME}.npz")
    if np.max(abs(d["load"]-choice["load"]))>1.e-7 or np.max(abs(d["q"]-choice["q_kvar"]))>1.e-9:
        raise ArithmeticError("The realized jobs, battery and Q must actually be those admitted by the certificate")
    if abs(d["fees"][0]-report.procurement_USD)>1.e-7 or abs(d["v"].min()-report.min_voltage)>2.e-8:
        raise ArithmeticError("Independent AC/economic check differs from the certified solution")
    one_day(NAME)
    normal_power((NAME,),"certified_release_accounts.csv",policy="M4")
def recovery(method=NAME,prefix="certified"):
    result=fault_missions((method,),prefix+"_recovery_missions.csv",policy="M4")
    if len(result)!=18:raise ArithmeticError("Incomplete paired fault population")
    result.to_csv(OUT/(prefix+"_recovery_cases.csv"),index=False)
def window(method=NAME,prefix="certified"):fast((method,),prefix+"_fast_window",prefix+"_fast_actions")
def uncertainty(method=NAME,prefix="certified"):
    cols=pd.read_csv(OUT/"paired_device_fabric_trials.csv",nrows=0).columns
    records=pd.DataFrame(method_trials(method,policy="M4"),columns=cols)
    records.to_csv(OUT/(prefix+"_device_fabric_trials.csv"),index=False)
def regulated(method=NAME,prefix="certified"):
    from feeder_voltage_experiment import run
    from paired_control_attribution import feeder
    feeder((method,),prefix+"_voltage_attribution.csv")
    run((method,),prefix=prefix+"_")

def networks(method=NAME,prefix="certified"):
    from time import perf_counter
    from mission_operating_atlas import complex_radial,background_records,seat_mission
    from grid_flexibility import severity_study
    d=np.load(OUT/f"day_{method}.npz")
    rows=[]
    for date,bp,bq in background_records():
        start=perf_counter()
        v,i,loss=complex_radial(bq,bp,d["pg"],d["q"],int(d["node"]))
        ms=1000*(perf_counter()-start)
        rows.append(dict(method=method,date=date,vmin=v.min(),vmax=v.max(),Imax_A=i.max(),
                    voltage_violation_min=5*((v<.95)|(v>1.05)).any(axis=1).sum(),
                    current_violation_min=5*(i>300.).any(axis=1).sum(),common_mission_USD=d["fees"].sum(),
                    feeder_loss_kWh=loss.sum()/12.,decision_ms=ms))
    pd.DataFrame(rows).to_csv(OUT/(prefix+"_historical_days.csv"),index=False)
    seat_mission(method,prefix+"_seat_occupancy.npz")
    severity_study((method,),prefix+"_grid_trials.csv")

if __name__=="__main__":
    args=sys.argv[1:]
    together=args[:1]==["coordinated"]
    if together:args=args[1:]
    actions={"admission":admission,"recovery":recovery,"window":window,"uncertainty":uncertainty,"networks":networks,"regulated":regulated}
    with threadpool_limits(1):
        if together:
            actions.pop("admission")
            from planned_metric_trials import matched_standby
            actions["standby"]=lambda method,prefix:matched_standby((method,),prefix+"_six_racks.csv")
            actions["accounts"]=lambda method,prefix:normal_power((method,),prefix+"_release_accounts.csv",policy="M4")
        for name in args or actions:
            if together:actions[name]("M4ramp14","coordinated")
            else:actions[name]()
            print(name,flush=True)
