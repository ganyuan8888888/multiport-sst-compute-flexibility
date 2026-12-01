"""Derive manuscript measurements from the four currently issued policies."""
import argparse
from threadpoolctl import threadpool_limits
from requalified_normal import CASES

def run(stage):
    if stage in ("all","histories"):
        import numpy as np
        import pandas as pd
        from inputs import OUT
        from thermal_event_history import mission
        from service_domain_projection import attributed_work
        from mission_operating_atlas import seat_mission
        seat_mission(CASES["M4"],"issued_seat_occupancy.npz")
        mission(tuple(CASES.values()),"issued_")
        z=pd.read_csv(OUT/"issued_budget_cases.csv").query("budget==9")
        masks={s:tuple(map(int,g.iloc[0])) for s,g in z.groupby("fault_slot")[["mask_A","mask_B","mask_C"]]}
        cols=pd.read_csv(OUT/"postfault_work_attribution.csv",nrows=0).columns
        recs=[pd.DataFrame(attributed_work(tag,m,masks),columns=cols).assign(method=m) for m,tag in CASES.items()]
        pd.concat(recs,ignore_index=True).to_csv(OUT/"issued_work_attribution.csv",index=False)
    if stage in ("all","density"):
        from mission_domain_trials import domain_density
        domain_density(CASES,"issued_")
    if stage in ("all","solids"):
        from issued_certificate_draw_data import run as certified_draw_data
        certified_draw_data()
    if stage in ("all","fast"):
        import pandas as pd
        from inputs import OUT
        from requalified_normal import fast
        rows=[dict(fast(m,tag,25),method=m) for m,tag in CASES.items()]
        pd.DataFrame(rows).to_csv(OUT/"issued_fast_100kW_s.csv",index=False)
    if stage in ("all","transfers"):
        from mission_domain_trials import daily_transfers
        daily_transfers(CASES,"issued_phase_redistribution.npz")
    if stage in ("all","modes"):
        from modal_mission import daily_spectra,independent_poles
        daily_spectra(CASES["M4"],"issued_mode_distribution.npz")
        independent_poles(CASES["M4"],"issued_mode_distribution.npz","issued_identified_poles.csv")
    if stage in ("all","atlas"):
        from mission_operating_atlas import atlas
        atlas(CASES["M4"],"issued_admission_atlas.npz")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",nargs="?",default="all",choices=["all","transfers","modes","atlas","fast","histories","density","solids"])
    with threadpool_limits(1):run(p.parse_args().stage)
