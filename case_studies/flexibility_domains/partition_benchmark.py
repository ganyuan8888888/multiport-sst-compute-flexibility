"""Incremental dyadic certification and independent out-of-box stress classification."""
from collections import Counter
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from region_certificate import Tile, evaluate, external_state
from support_certification import PointReplay
from inputs import OUT


class CertificateTree:
    def __init__(self,root,state):
        self.root=root
        self.state=state
        self.extent=root.high-root.low
        self.open=[root]
        self.accepted=[]
        self.unproved=[]
        self.layers={}
        self.reasons={}
        self.work=0.
        self.tested=0

    def refine(self,max_depth):
        remaining=[]
        start=perf_counter()
        reasons=Counter()
        for tile in self.open:
            result=evaluate(tile,self.state)
            self.tested+=1
            reasons["accepted" if result["accepted"] else result["reason"]]+=1
            if result["accepted"]:
                self.accepted.append((tile,result))
            else:
                self.unproved.append((tile,result))
                remaining.extend(tile.children(self.extent))
        self.work+=perf_counter()-start
        self.reasons[max_depth]=reasons
        count=len(self.accepted)+len(self.unproved)
        covered=sum(np.prod((x.high-x.low)/self.extent) for x,_ in self.accepted)
        self.layers[max_depth]=dict(depth=max_depth,leaves=count,inner=len(self.accepted),
                                    fraction=covered,cumulative_seconds=self.work,
                                    physical_boxes_evaluated=self.tested)
        self.open=remaining
        self.unproved=[]

    def membership(self,queries):
        q=np.asarray(queries)
        inside=np.zeros(len(q),bool)
        if len(self.accepted)==0:
            return inside
        for tile,_ in self.accepted:
            inside|=np.all((q>=tile.low)&(q<=tile.high),axis=1)
        return inside

    def index_query(self,queries):
        """Binary traversal using dyadic branch addresses, without scanning every leaf."""
        terminal=set()
        depth_max=max((t.depth for t,_ in self.accepted),default=0)
        for tile,res in self.accepted:
            center=(tile.mid-self.root.low)/self.extent
            path=0
            lo=np.zeros(3)
            hi=np.ones(3)
            for _ in range(tile.depth):
                axis=int(np.argmax(hi-lo))
                mid=.5*(lo[axis]+hi[axis])
                go=center[axis]>mid
                path=(path<<1)|int(go)
                if go:lo[axis]=mid
                else:hi[axis]=mid
            terminal.add((tile.depth,path))
        decisions=[]
        tic=perf_counter()
        for x in queries:
            y=(x-self.root.low)/self.extent
            if np.any(y<0.) or np.any(y>1.):
                decisions.append(False);continue
            lo=np.zeros(3);hi=np.ones(3)
            path=0
            found=False
            for level in range(depth_max+1):
                if (level,path) in terminal:
                    found=True;break
                ax=int(np.argmax(hi-lo))
                mid=(lo[ax]+hi[ax])*.5
                side=y[ax]>mid
                path=(path<<1)|int(side)
                if side:lo[ax]=mid
                else:hi[ax]=mid
            decisions.append(found)
        return np.asarray(decisions),1.e6*(perf_counter()-tic)/len(queries)


def stress(policy="M4",prefix=""):
    state=external_state(policy,168,False)
    root=Tile(np.array([-40000.,-40000.,-1050000.]),np.array([470000.,470000.,1200000.]))
    tree=CertificateTree(root,state)
    oracle=PointReplay(state)
    fractions=qmc.Sobol(3,scramble=True,seed=39647).random_base2(10)
    q=root.low+fractions*(root.high-root.low)
    valid=[]
    margins=[]
    for x in q:
        guards,qcap,amps,tend=oracle.quantities(x[0],x[1])
        ok=np.all(guards>=0.) and abs(x[2])<=qcap
        valid.append(ok)
        margins.append((qcap-abs(x[2]))/1000.)
    valid=np.array(valid)
    hist=[]
    records=[]
    for depth in range(0,14):
        tree.refine(depth)
        indexed,access_us=tree.index_query(q)
        if not np.array_equal(indexed,tree.membership(q)):
            raise ArithmeticError("Dyadic search and exact box enumeration disagree.")
        if np.any(indexed&~valid):
            raise ArithmeticError("Expanded domain contains a false-positive certificate.")
        row=tree.layers[depth].copy()
        row.update(reference_feasible=int(valid.sum()),count=len(valid),
                   missed=int((~indexed&valid).sum()),accepted=int(indexed.sum()),
                   false_positive=int((indexed&~valid).sum()),query_us=access_us)
        hist.append(row)
        if depth in (8,10,12,13):
            for i,(x,j,k) in enumerate(zip(q,indexed,valid)):
                records.append((depth,i,x[0]/1000.,x[1]/1000.,x[2]/1000.,j,k,margins[i]))
    pd.DataFrame(hist).to_csv(OUT/(prefix+"expanded_partition.csv"),index=False)
    pd.DataFrame(records,columns=["depth","sample","P_A_kW","P_B_kW","Q_kvar","certified","reference","Q_guard_kvar"]).to_csv(OUT/(prefix+"expanded_reference_points.csv"),index=False)
    if prefix:
        rows=[(depth,criterion,number,sum(counts.values()))
              for depth,counts in tree.reasons.items() for criterion,number in counts.items()]
        pd.DataFrame(rows,columns=["depth","criterion","boxes","evaluated_at_depth"]).to_csv(
            OUT/(prefix+"partition_disposition.csv"),index=False)
    return pd.DataFrame(hist)


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        print(stress().tail(5).to_string(index=False))
