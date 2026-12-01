"""Pair normal-day, matched-fault and frequency-response observations without prescribing their rank."""
import json
import numpy as np
import pandas as pd
from inputs import OUT
from comparison_design import fast_result, validate_frozen_inputs

METHODS=("M1","M2","M3","M4ramp14")
def csv(stem):return pd.read_csv(OUT/(stem+".csv"))

def daily_and_faults():
    bills=[];sensitivity=[];pairs=[]
    base=csv("dual_feed_cases");normal=csv("normal_release_accounts")
    base=pd.concat([base[~base.method.isin(["M1","M2"])],csv("external_fault_cases")],ignore_index=True)
    post=csv("coordinated_recovery_cases").set_index(["fault_slot","failed_port"]).sort_index()
    for m in METHODS:
        fee=np.load(OUT/f"day_{m}.npz")["fees"].astype(float)
        reserve=csv("coordinated_release_accounts") if m==METHODS[-1] else normal[normal.method==m]
        bills.append(dict(method=m,grid_USD=fee[0],delay_USD=fee[1],placement_USD=fee[2],storage_USD=fee[3],
                modeled_damage_USD=fee[4],reserve_USD=reserve.standby_USD.sum(),total_USD=fee.sum()+reserve.standby_USD.sum()))
    cost=pd.DataFrame(bills).set_index("method")
    for m in METHODS[:-1]:
        ctl=base[base.method==m].set_index(["fault_slot","failed_port"]).sort_index()
        if not ctl.index.equals(post.index) or len(ctl)!=18:raise ArithmeticError("Fault cases are not paired")
        recovery=ctl.recovery_electricity_USD-post.recovery_electricity_USD
        gained=(ctl.final_debt_server_s-post.final_debt_server_s)/3600.
        for idx in ctl.index:
            pairs.append((m,idx[0],idx[1],bool(ctl.at[idx,"all_restored"]),bool(post.at[idx,"all_restored"]),
                          gained.loc[idx],recovery.loc[idx]))
        premium=cost.loc[METHODS[-1],"total_USD"]-cost.loc[m,"total_USD"]
        for per_day in (1/365.,1/30.,.1,1.):
            value=(premium/per_day-recovery.mean())/gained.mean() if gained.mean()>0 else np.nan
            sensitivity.append((m,per_day,premium,recovery.mean(),gained.mean(),value))
    cost.to_csv(OUT/"normal_cost_breakdown.csv")
    pd.DataFrame(pairs,columns="baseline slot failed_port restored_baseline restored_M4 extra_work_served_server_h recovery_energy_cost_saved_USD".split()).to_csv(OUT/"matched_fault_differences.csv",index=False)
    pd.DataFrame(sensitivity,columns="baseline hypothetical_events_per_day daily_premium_USD mean_recovery_energy_cost_saved_USD mean_work_served_gain_server_h break_even_USD_per_unfinished_server_h".split()).to_csv(OUT/"paired_fault_cost_thresholds.csv",index=False)

def control_swaps():
    comparisons=[]
    for m in ("M1","M3","M4ramp14"):
        d=csv("cross_fast_"+m)
        for slot,g in d.groupby("slot"):
            a=g.set_index("design").loc["Aggregate"];b=g.set_index("design").loc["Multiport"]
            for name in ("pcc_sd_kW","bus_sd_V","winding_sd_A","storage_throughput_kWh","minimum_decay_s"):
                comparisons.append((m,slot,name,a[name],b[name],b[name]-a[name]))
    pd.DataFrame(comparisons,columns="fixed_schedule slot metric aggregate multiport multiport_minus_aggregate".split()).to_csv(OUT/"schedule_controller_swaps.csv",index=False)

def methods():
    tables=json.loads((OUT/"seven_result_tables.json").read_text("utf8"))
    rows=[]
    def add(context,k,name,m,v0,v1,sign):
        delta=v1-v0
        rel=(100.*delta/abs(v0)) if v0 else np.nan
        tol=1.e-13*max(1,abs(v0),abs(v1))
        verdict="equal_at_reported_resolution" if abs(delta)<=tol else ("depends_on_service" if sign==0 else ("M4_better" if sign*delta>0 else "baseline_better"))
        rows.append((context,k,name,m,v0,v1,delta,rel,verdict))
    # Capability, absolute current and economic objectives have different physical directions.
    # Energy actually exchanged, migrated bytes, reserve in use and transfer cost reflect service decisions.
    directions={"R5":[-1,-1,1,-1,1,1,1,-1,-1,-1,-1,1,-1,-1,-1],
                "R6":[-1,1,-1,-1,-1,-1,1,-1,1,-1]}
    for j in (4,5):
        section=tables[j];k=section["id"]
        if len(section["rows"])!=len(directions[k]):raise ValueError("Missing metric direction "+k)
        for row,sign in zip(section["rows"],directions[k]):
            for pos,m in enumerate(METHODS[:-1],1):
                try:v0=float(row[pos].replace(",",""));v1=float(row[-1].replace(",",""))
                except ValueError:continue
                add("paper_table",k,row[0].split("\n")[0],m,v0,v1,sign)
    robust=tables[6]
    fields=("safety_percent","restored_percent","cost_USD","time_ms")
    values=robust.get("scenario_values")
    if values is None:
        # Earlier seven-column tables carry identifiers and metrics together.
        values=[dict(scenario=row[0],method=row[2],**dict(zip(fields,row[3:]))) for row in robust["rows"]]
    for scenario,group in pd.DataFrame(values).groupby("scenario",sort=False):
        arm=group.set_index("method",verify_integrity=True)
        if set(arm.index)!={"M1","M2","M3","M4"}:raise ValueError("R7 methods are unpaired")
        for field,label,sign in zip(fields,robust["headers"][-4:],(-1,1,-1,-1)):
            v=pd.to_numeric(arm[field],errors="coerce")
            for method in ("M1","M2","M3"):
                if pd.notna(v.at[method]) and pd.notna(v.at["M4"]):
                    add(scenario,"R7",label,method,float(v.at[method]),float(v.at["M4"]),sign)
    # Out-of-sample fault and grid trials belong to R19 under the original R7 template.
    for prefix,baseline,metrics in (("coordinated_device_fabric_trials","paired_device_fabric_trials",
        (("restored",1),("thermal_current_ok",1),("debt_server_s",-1),("rollback_server_s",-1),("slot_plus_recovery_USD",-1))),
        ("coordinated_grid_trials","out_of_sample_smart",(("below_voltage",-1),("above_voltage",-1),("above_current_after",-1)))):
        proposed=csv(prefix);other=csv(baseline)
        for m in METHODS[:-1]:
            subset=other[other.method==m]
            if len(subset)!=len(proposed):raise ArithmeticError("Unpaired out-of-sample replications")
            for col,sign in metrics:add(prefix,"R19",col,m,float(subset[col].mean()),float(proposed[col].mean()),sign)
    for result,context in (("formal_policy_feeder","formal_issued_actions"),("regulated_feeder_mission","engineering_price_proxy"),("feeder_duration_dispatch","engineering_duration_battery"),
                           ("feeder_job_duration_dispatch","engineering_duration_jobs_and_storage")):
        dispatch=csv(result)
        if context=="formal_issued_actions":dispatch=dispatch[dispatch.source_pu==1.02]
        if context=="engineering_price_proxy":
            dispatch=pd.concat([dispatch[dispatch.method!="M4"],csv("coordinated_regulated_feeder_mission").assign(method="M4")])
        for m in METHODS[:-1]:
            add(context,"R16d","voltage_violation_min",m,5*dispatch[dispatch.method==m].voltage_violation.sum(),
                5*dispatch[dispatch.method=="M4"].voltage_violation.sum(),-1)
    validate_frozen_inputs()
    for frac in (.25,.5,1.):
        measured={}
        for m in METHODS:
            d=csv(fast_result(m));measured[m]=d[d.ramp_fraction==frac].iloc[0]
        for metric,sign in (("pcc_sd_kW",-1),("pcc_p2p_kW",-1),("pcc_ramp_P95_kW_s",-1),("bus_sd_V",-1),
            ("bus_max_deviation_pct",-1),("winding_sd_A",-1),("maximum_winding_RMS_A",-1),("minimum_decay_s",1),
            ("minimum_return_singular_value",1),("storage_throughput_kWh",0),("band_low_kW2",-1),("band_mid_kW2",-1),("band_high_kW2",-1)):
            for m in METHODS[:-1]:add(f"14:00_{int(400*frac)}kW/s","R17",metric,m,measured[m][metric],measured[METHODS[-1]][metric],sign)
    windows={m:csv("paired_windows_"+m).set_index("slot") for m in METHODS}
    for slot in (96,168,216):
        for metric,sign in (("pcc_sd_kW",-1),("bus_sd_V",-1),("winding_sd_A",-1),("minimum_decay_s",1)):
            for m in METHODS[:-1]:
                add(f"matched_candidates_{slot//12:02d}h_100kW/s","R17",metric,m,
                    windows[m].loc[slot,metric],windows[METHODS[-1]].loc[slot,metric],sign)
    trials=csv("balanced_standby_all_methods")
    trials["restricted_time_s"]=np.where(trials.restored,trials.last_durable_s,1800.)
    means=trials.groupby(["racks","method"]).agg(restored_cases=("restored","sum"),
        debt_server_s=("debt_server_s","mean"),restricted_time_s=("restricted_time_s","mean"))
    for racks in (0,3,6,9,12):
        for metric,sign in (("restored_cases",1),("debt_server_s",-1),("restricted_time_s",-1)):
            for m in METHODS[:-1]:
                add(f"matched_{racks}_racks","R6",metric,m,means.loc[(racks,m),metric],
                    means.loc[(racks,METHODS[-1]),metric],sign)
    pd.DataFrame(rows,columns="case panel metric baseline baseline_value proposed_value signed_difference signed_percent verdict".split()).to_csv(OUT/"method_perf_differences.csv",index=False,encoding="utf-8-sig")

def attribution():
    # Use the same high-precision plant for the pre-upgrade M4, earlier engineering
    # revision and published revision. Only the latter participates in the main table.
    a=csv("prior_proposed_fast_M4ramp14").set_index("ramp_fraction")
    b=csv("precision_fast_M4ramp14").set_index("ramp_fraction")
    c=csv(fast_result("M4ramp14")).set_index("ramp_fraction")
    rows=[]
    names=("pcc_sd_kW","bus_sd_V","winding_sd_A","storage_throughput_kWh","minimum_decay_s")
    # The unmodified nominal cohort and its original compensation can be paired
    # with the same controller on M3 independently of the upgraded controller.
    m3=csv(fast_result("M3")).set_index("ramp_fraction")
    for f in (.25,.5,1.):
        for k in names:
            rows.append((400*f,k,m3.at[f,k],a.at[f,k],b.at[f,k],c.at[f,k],
                         c.at[f,k]-a.at[f,k],c.at[f,k]-b.at[f,k]))
        if c.at[f,"bus_sd_V"]>a.at[f,"bus_sd_V"]+1e-10 or c.at[f,"winding_sd_A"]>a.at[f,"winding_sd_A"]+1e-10:
            raise ArithmeticError("Proposed controller failed its self-referenced internal limits")
    pd.DataFrame(rows,columns="slew_kW_s metric original_M3 original_M4 grid_weighted_M4 published_M4 published_minus_original_M4 published_minus_grid_weighted_M4".split()).to_csv(OUT/"m4_control_changes.csv",index=False)
    d=csv("formal_policy_feeder").query("source_pu==1.02")
    p=d[d.method=="M4"].set_index("slot")
    hard=csv("feeder_unavoidable_voltage").set_index("slot")
    parts=[]
    for label in ("M1","M2","M3"):
        ref=d[d.method==label].set_index("slot")
        parts.append(pd.DataFrame(dict(baseline=label,slot=p.index,baseline_P_kW=ref.P_kW,M4_P_kW=p.P_kW,
            baseline_Q_kvar=ref.Q_delivered_kvar,M4_Q_kvar=p.Q_delivered_kvar,
            baseline_minimum_pu=ref.minimum_pu,M4_minimum_pu=p.minimum_pu,baseline_violation=ref.voltage_violation,
            M4_violation=p.voltage_violation,limiting_bus=p.limiting_bus,unavoidable=hard.necessarily_violated)))
    pd.concat(parts).to_csv(OUT/"formal_voltage_threshold_pairs.csv",index=False)

if __name__=="__main__":
    daily_and_faults();control_swaps();methods();attribution()
