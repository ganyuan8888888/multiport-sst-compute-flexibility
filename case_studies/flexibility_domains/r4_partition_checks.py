"""Reconstruct R4 inner domains independently from their recorded continuous proofs."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import qmc
from inputs import OUT
from region_certificate import external_state
from support_certification import PointReplay
from reactive_prism_certificate import ROOT_LOW,ROOT_HIGH
from r4_partition_coverage import LEVELS

ORDER=("small","coarse","medium","high","full")


def geometry(cells,proofs):
    # Verify by elementary closed rectangles, including degenerate daily cuts.
    for scope,whole in cells.groupby("level"):
        for slot,group in whole.groupby("slot"):
            name="expanded" if scope in LEVELS.values() else scope
            p=proofs[(proofs.scope==name)&(proofs.slot==slot)]
            if p.empty or not ((p.contraction<1)&(p.decay_lower_s>=6)&(p.temp_upper_C<=88)).all():
                raise ArithmeticError(f"Invalid physical proof: {scope}/{slot}")
            edges=[]
            for lo,hi in (("lo_a_W","hi_a_W"),("lo_b_W","hi_b_W")):
                edges.append(np.unique(np.r_[group[lo],group[hi],p[lo],p[hi]]))
            def part(edges,lo,hi):
                if len(edges)==1:return slice(0,1)
                return slice(edges.searchsorted(lo),edges.searchsorted(hi))
            matrix=np.full(tuple(max(1,len(a)-1) for a in edges),np.inf)
            for t in p.itertuples():
                idx=(part(edges[0],t.lo_a_W,t.hi_a_W),part(edges[1],t.lo_b_W,t.hi_b_W))
                matrix[idx]=np.minimum(matrix[idx],t.loss_upper_W)
            for b in group.itertuples():
                sub=matrix[part(edges[0],b.lo_a_W,b.hi_a_W),part(edges[1],b.lo_b_W,b.hi_b_W)]
                if not sub.size or sub.max()>b.loss_upper_W+1e-7:
                    raise ArithmeticError("Cell loss cut does not cover all of its verified power plane")


def edge_replay():
    cells=pd.read_csv(OUT/"r4_partition_cells.csv")
    state=external_state("M4",168);oracle=PointReplay(state)
    design=qmc.Sobol(2,scramble=True,seed=711933).random_base2(7)
    pa,pb=(np.array([-40000.,-40000.])+design*490000).T
    rows=[]
    for i,(a,b) in enumerate(zip(pa,pb)):
        trip,qref,_,_=oracle.quantities(a,b)
        if not (trip>=0).all():raise ArithmeticError("Domain proof contradicted by edge replay")
        for depth,scope in LEVELS.items():
            sel=cells[(cells.level==scope)&(cells.lo_a_W<=a)&(a<=cells.hi_a_W)&(cells.lo_b_W<=b)&(b<=cells.hi_b_W)]
            pbound=abs(a+b+state.p3)+sel.loss_upper_W.min()
            qbound=np.sqrt((1.25e6*state.voltage_floor-1e-7)**2-pbound**2)
            for sign in (-1,1):
                limit=ROOT_HIGH[2] if sign==1 else -ROOT_LOW[2]
                ref=min(limit,qref);inside=min(limit,qbound)
                if not np.isfinite(inside) or inside>ref+1e-6: raise ArithmeticError("Unsafe reactive edge")
                rows.append((scope,i,a,b,sign,inside/1000,ref/1000,(ref-inside)/1000))
    pd.DataFrame(rows,columns="level sample A_W B_W Q_sign inner_kvar reference_kvar gap_kvar".split()).to_csv(OUT/"r4_reactive_edge_checks.csv",index=False)


def summarize():
    measured=pd.read_csv(OUT/"r4_partition_coverage.csv")
    point=pd.read_csv(OUT/"r4_partition_points.csv")
    ray=pd.read_csv(OUT/"r4_partition_directions.csv")
    proof=pd.read_csv(OUT/"r4_partition_proofs.csv")
    cells=pd.read_csv(OUT/"r4_partition_cells.csv")
    edge=pd.read_csv(OUT/"r4_reactive_edge_checks.csv")
    geometry(cells,proof)
    if point.duplicated(["level","slot","population","sample"]).any():
        raise ArithmeticError("Duplicate R4 point")
    if len(edge)!=3*2*128 or edge.duplicated(["level","sample","Q_sign"]).any() or edge.gap_kvar.min() < -1e-8:
        raise ArithmeticError("Incomplete or unsafe held-out reactive edge")
    expected={("small","primary"):(1,81),("full","primary"):(48,103)}
    for l in LEVELS.values():
        expected[(l,"primary")]=(1,1024);expected[(l,"holdout")]=(1,512)
    if set(expected)!=set(measured.groupby(["level","population"]).groups):
        raise ArithmeticError("Missing R4 sample population")
    for key,(states,n) in expected.items():
        mask=(measured.level==key[0])&(measured.population==key[1]);d=measured[mask]
        if d.slot.nunique()!=states or len(d)!=states or not d.samples.eq(n).all():raise ArithmeticError(key)
        for t in d.itertuples():
            p=point[(point.level==t.level)&(point.population==t.population)&(point.slot==t.slot)]
            rays=ray[(ray.level==t.level)&(ray.slot==t.slot)]
            boxes=cells[(cells.level==t.level)&(cells.slot==t.slot)]
            directions=48 if t.level in LEVELS.values() else 2
            if (len(p)!=n or len(rays)!=directions or t.cells!=len(boxes) or
                    not np.isclose(t.gap_kW,rays.error_kW.mean())):
                raise ArithmeticError((key,"inconsistent geometry"))
            fp=(p.accepted&~p.reference).sum()
            if (fp!=t.false_positive or fp or p.reference.sum()!=t.reference or
                    p.accepted.sum()!=t.accepted or t.reference==0 or t.offline_s<=0 or t.online_us<=0):
                raise ArithmeticError((key,"pointwise replay mismatch"))
    primary=measured[measured.population=="primary"]
    results=[]
    for level in ORDER:
        d=primary[primary.level==level]
        total=int(d.reference.sum());accepted=int(d.accepted.sum());rate=100.*accepted/total
        hold=measured[(measured.level==level)&(measured.population=="holdout")]
        e=edge[edge.level==level]
        results.append(dict(level=level,cells=int(d.cells.sum()),proof_checks=int(d.proof_checks.sum()),
            reference=total,accepted=accepted,coverage=rate,minimum_state_coverage=(100.*d.accepted/d.reference).min(),
            false_positive=int(d.false_positive.sum()),false_percent=100*d.false_positive.sum()/accepted,
            gap_kW=float(d.gap_kW.mean()),offline_s=float(d.offline_s.sum()),online_us=float(d.online_us.mean()),
            holdout_accepted=int(hold.accepted.sum()),holdout_reference=int(hold.reference.sum()),
            reactive_edges=len(e),max_reactive_gap_kvar=float(e.gap_kvar.max()) if len(e) else None))
    return results


if __name__=="__main__":
    with threadpool_limits(1):
        edge_replay()
        print(pd.DataFrame(summarize()).to_string(index=False))
