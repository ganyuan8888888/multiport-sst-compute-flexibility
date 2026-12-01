"""Match the exact same physical standby rack identities across all four scheduling methods."""
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from checkpoints import normal
from rack_transfer import rack_loads,decide_fault
from task_recovery import PortRecovery

def run():
    results=[]
    for m in ("M1","M2","M3","M4ramp14"):
        foundation=rack_loads(m);jobs=normal(m,save=False)
        policy="M4" if m=="M4ramp14" else m
        for count in range(5):
            for slot in (48,96,144,168,216,252):
                bits=sum(1<<((slot//6+j)%4) for j in range(count))
                fixed=(bits,)*3
                for port in range(3):
                    mask,route,circuit,_,_=decide_fault(policy,slot,port,foundation,override=fixed,arm_limit=3*count)
                    if tuple(mask)!=fixed:raise ArithmeticError("Actual reserved identifiers differ")
                    proc=PortRecovery(m,port,slot,6,jobs,wiring=(route,circuit,foundation[0]))
                    result,_=proc.run()
                    results.append((m,3*count,slot,port+1,bits,result["all_restored"],result["final_debt_server_s"],
                        result["rollback_at_fault_server_s"],result["recovery_electricity_USD"],result["last_durable_s"]))
    table=pd.DataFrame(results,columns="method racks slot failed_port bits restored debt_server_s rollback_server_s extra_USD last_durable_s".split())
    check=pd.concat([pd.read_csv(OUT/"matched_six_rack_allocation.csv"),pd.read_csv(OUT/"coordinated_six_racks.csv")])
    check=check[(check.allocation=="Fixed six")&check.schedule.isin(["M3","M4ramp14"])].rename(columns={"schedule":"method","fault_port":"failed_port"})
    compare=table[table.racks==6].merge(check,on=["method","slot","failed_port"])
    if len(compare)!=36 or not (compare.restored_x==compare.restored_y).all():raise ArithmeticError("Prior six-rack control differs")
    table.to_csv(OUT/"balanced_standby_all_methods.csv",index=False)
if __name__=="__main__":
    with threadpool_limits(1):run()
