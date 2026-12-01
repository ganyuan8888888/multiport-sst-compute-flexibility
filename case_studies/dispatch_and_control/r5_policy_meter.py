"""Issue the timed R5 controller's actual schedule and meter all four native policies."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from dispatch import replay_day
from commutation_losses import one_day
from r5_service_evidence import job_service
from m4_dispatch_refinement import regulate_voltage
from requalified_normal import run as meter
from preventive_voltage_response import derive_floors,verify_endpoints
from checkpoints import normal

TAG="M4onlineService"
POLICIES={"M1":"M1","M2":"M2","M3":"M3thermalAllocation","M4":TAG}


def issue():
    bundle=np.load(OUT/"m4_accelerated_issued_action.npz")
    clocks=pd.read_csv(OUT/"m4_deployed_clocks.csv")
    if not clocks.firm_action.all() or len(clocks)!=3:raise ArithmeticError("Missing valid complete clocks")
    plan=bundle["plan"]
    np.savez_compressed(OUT/f"assign_{TAG}.npz",plan=plan)
    b,e=bundle["battery"],bundle["energy"]
    day=replay_day("M4",plan,(b,e),fixed_reactive=bundle["q"],destination=OUT/f"day_{TAG}.npz",phase_adjustment=bundle["phase_adjustment"])
    day["recovery_energy_floor"]=43.5
    np.savez_compressed(OUT/f"day_{TAG}.npz",**day)
    one_day(TAG)
    arrivals=np.load(OUT/"day_input.npz")["inference"]
    _,hot=derive_floors(day,arrivals)
    check=verify_endpoints(day,arrivals,b,e,hot)
    if (check.recovery_slack.min()<0 or check.winding_headroom_A.min()<0 or check.phase_headroom_rad.min()<0 or
            check.decay_bound_s.min()<6 or check.peak_junction_bound_C.max()>88):raise ArithmeticError("Final deployment failed certification")
    check.to_csv(OUT/"r5_policy_endpoint_checks.csv",index=False)
    job_service(TAG,"r5_policy",POLICIES["M3"])
    jobs,_,hist=normal(TAG,save=False)
    pd.DataFrame(hist.log).to_csv(OUT/"r5_policy_m4_acknowledgements.csv",index=False)
    pd.DataFrame(hist.tail_moves).to_csv(OUT/"r5_policy_m4_handoffs.csv",index=False)


def run():
    issue()
    times=[pd.read_csv(OUT/"matched_full_online_clocks.csv").query("method in ['M1','M2','M3']"),
           pd.read_csv(OUT/"m4_deployed_clocks.csv")]
    times=pd.concat(times,ignore_index=True)
    times.to_csv(OUT/"r5_policy_complete_clocks.csv",index=False)
    m1=np.load(OUT/"day_M1.npz")["load"].sum(1)
    active={"M1":12*(m1>.85*1250).astype(int),"M2":0,"M3":0,"M4":9}
    # Dispatch Q is already issued. Apply the standard current-limit projection
    # and AC meter to each method, without optimizing the voltage of another method.
    service=pd.read_csv(OUT/"r5_policy_job_completion_audit.csv").set_index("method")
    meter(POLICIES,"r5_policy","r5_policy_complete_clocks",standby_counts=active,
          confirmed_work=100*service.delivered_slots/service.requested_slots)


if __name__=="__main__":
    with threadpool_limits(1):run()
