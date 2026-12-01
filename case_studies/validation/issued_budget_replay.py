"""Equal installed racks, all allowed budgets, and the four issued pre-event schedules."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT,DT
from requalified_normal import CASES
from checkpoints import normal
from rack_transfer import TransferEquipment,rack_loads,decide_fault
from standby_gang_predecessor import prospective_cost,select_mask,SLOTS
from task_recovery import PortRecovery

def run():
    foundation={m:rack_loads(tag) for m,tag in CASES.items()}
    starts={m:normal(tag,save=False) for m,tag in CASES.items()}
    price=np.load(OUT/"day_input.npz")["price"]
    watts=TransferEquipment().armed_standby_w
    rows=[]
    for slot in SLOTS:
        exposures=np.maximum.reduce([prospective_cost(slot,foundation[m],starts[m]) for m in CASES])
        for budget in range(13):
            mask=select_mask(exposures,budget)
            if sum(bin(x).count("1") for x in mask)!=budget:raise ArithmeticError("Unequal installed rack count")
            for m,tag in CASES.items():
                for port in range(3):
                    _,route,circuit,_,_=decide_fault(m,slot,port,foundation[m],override=mask,arm_limit=budget)
                    recovery=PortRecovery(tag,port,slot,6,starts[m],wiring=(route,circuit,foundation[m][0]))
                    result=recovery.run()[0]
                    standby=budget*watts*price[slot]*DT/1e6
                    rows.append(dict(result,method=m,budget=budget,mask_A=mask[0],mask_B=mask[1],mask_C=mask[2],
                                     standby_USD=standby,total_USD=standby+result["recovery_electricity_USD"]))
        print("Fault and standby replay",slot,len(rows),flush=True)
    g=pd.DataFrame(rows)
    if len(g)!=936 or g.duplicated(["method","budget","fault_slot","failed_port"]).any():raise ArithmeticError("Incomplete replay")
    g.to_csv(OUT/"issued_budget_cases.csv",index=False)
    g.groupby(["budget","method"]).agg(successes=("all_restored","sum"),mean_debt=("final_debt_server_s","mean"),
        mean_cost_USD=("total_USD","mean"),mean_recovery_s=("last_durable_s","mean")).reset_index().to_csv(OUT/"issued_budget_summary.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
