"""Use the current chip dissipations and the common standby layout in the two independent replay panels."""
import argparse
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from requalified_normal import CASES
from independent_event_replay import independent_contact,thermal_windows
from package_study import mesh_mission
from rack_transfer import decide_fault,rack_loads
from external_thermal_and_service import service

def heat():
    mesh_mission(CASES["M4"],"issued_package_mission.csv")
    thermal_windows("issued_package_mission.csv","issued_paired_mesh_mission.csv")

def contact():
    policy=CASES["M4"]
    site=rack_loads(policy)
    src=pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9 and fault_slot==168 and failed_port==2 and method=='M4'").iloc[0]
    mask=tuple(int(src["mask_"+c]) for c in "ABC")
    _,route,paths,_,_=decide_fault("M4",168,1,site,override=mask)
    rows=[]
    for k,path in enumerate(paths):
        if path is None:continue
        rows.append(dict(slot=168,failed_port=2,rack=k+1,alternate_port=1+route[k],
                         nominal_rack_kW=site[0][168,1,k],armed=(mask[1]>>k)&1,**vars(path)))
    if not any(r["rack"]==2 for r in rows):raise ValueError("The published rack has no electrical transfer path")
    pd.DataFrame(rows).to_csv(OUT/"issued_rack_circuits.csv",index=False)
    independent_contact("issued_rack_circuits.csv","issued_")
    service(policy,"issued_",9)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["heat","contact","all"],default="all",nargs="?")
    mode=ap.parse_args().mode
    with threadpool_limits(1):
        if mode in ("heat","all"):heat()
        if mode in ("contact","all"):contact()
