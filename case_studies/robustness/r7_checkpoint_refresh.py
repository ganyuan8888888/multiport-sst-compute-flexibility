"""Verify whether reloading a newer acknowledged checkpoint clears remaining due work."""
import pandas as pd
from time import perf_counter
from threadpoolctl import threadpool_limits
from inputs import OUT
from requalified_normal import CASES
from r7_three_rack_design import three_rack_plant,ledger,recourse,service
from r7_checkpoint_shares import FINE,COARSE,CANDIDATES,SERVICE_COLS,healthy_writes,build_policy
from m4_checkpoint_policy import issued_reservations


def run():
    with threadpool_limits(1):
        start=perf_counter()
        rules=pd.read_csv(OUT/"r7_checkpoint_share_rules.csv")
        rules["allow_refresh"]=False
        issued=pd.read_csv(OUT/"r7_three_rack_layout.csv").set_index("slot")
        first=pd.read_csv(OUT/"r7_checkpoint_share_trials.csv")
        nominal=ledger(CASES["M4"],1.);plant=three_rack_plant("M4")
        rows=[]
        for r in rules.itertuples():
            selected=first[(first.slot==r.slot)&(first.port==r.port)&(first.rule==r.rule)].set_index("bandwidth")
            if r.failures==0:
                rules.loc[r.Index,"allow_refresh"]=False
                continue
            mask=tuple(int(issued.loc[r.slot,"mask_"+p]) for p in "ABC")
            wire=recourse("M4",plant,r.slot,r.port,mask,{})
            targets=healthy_writes(nominal,r.slot,r.port)
            weights=issued_reservations(nominal,r.slot,r.port)
            histories={b:ledger(CASES["M4"],b) for b in FINE}
            cache={}
            def score(j,levels):
                params=CANDIDATES[j];policy=build_policy(targets,params);policy.allow_refresh=True
                for bw in levels:
                    if (j,bw) not in cache:
                        outcome=service("M4",plant,r.slot,r.port,bw,histories[bw],wire,weights,bandwidth_policy=policy,order=params[-1])
                        cache[j,bw]=outcome
                        rows.append(dict(slot=r.slot,port=r.port,rule=j,bandwidth=bw,previous_deficit=selected.loc[bw,"deficit"],**outcome))
                data=[cache[j,b] for b in levels]
                return sum(not v["success"] for v in data),max(v["deficit"] for v in data),sum(v["deficit"] for v in data),max(v["duration_s"] for v in data),j
            ranking=sorted(range(len(CANDIDATES)),key=lambda j:score(j,COARSE))
            coarse_best=score(ranking[0],COARSE)[:3]
            finalists={r.rule,*ranking[:3],*(j for j in ranking if score(j,COARSE)[:3]==coarse_best)}
            chosen=min(sorted(finalists),key=lambda j:score(j,FINE))
            new=[cache[chosen,bw] for bw in FINE]
            active=all(v["deficit"]<=selected.loc[b,"deficit"]+1e-6 for b,v in zip(FINE,new)) and any(
                v["deficit"]<selected.loc[b,"deficit"]-1e-6 for b,v in zip(FINE,new))
            rules.loc[r.Index,"allow_refresh"]=bool(active)
            if active:
                h,read,write,order=CANDIDATES[chosen]
                for key,value in (("rule",chosen),("healthy_share",h),("restore_share",read),("commit_share",write),("order",order)):
                    rules.loc[r.Index,key]=value
                rules.loc[r.Index,"failures"]=sum(not v["success"] for v in new)
                rules.loc[r.Index,"worst_debt_server_s"]=max(v["deficit"] for v in new)
                rules.loc[r.Index,"total_debt_server_s"]=sum(v["deficit"] for v in new)
        pd.DataFrame(rows,columns=["slot","port","rule","bandwidth","previous_deficit",*SERVICE_COLS]).to_csv(OUT/"r7_checkpoint_refresh_trials.csv",index=False)
        rules["refresh_design_s"]=perf_counter()-start
        rules.to_csv(OUT/"r7_checkpoint_deployed_rules.csv",index=False)
        print(rules[["slot","port","rule","allow_refresh","before_failures","failures","worst_debt_server_s"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
