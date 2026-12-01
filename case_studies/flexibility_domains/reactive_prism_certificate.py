"""Certify A/B power boxes once and solve their AFE reactive limits analytically.

Conditional on the same frozen recovery, battery, and thermal state as the 3-D
benchmark, only the AFE norm contains Q. Each two-dimensional certificate thus
extends to an interval of Q. Parents remain available when a child is unresolved.
"""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from region_certificate import Tile,evaluate,external_state
from support_certification import CartesianUnion,PointReplay

ROOT_LOW=np.array([-40e3,-40e3,-1050e3])
ROOT_HIGH=np.array([470e3,470e3,1200e3])
LEVELS=(6,8,10,12)
class PrismIndex:
    """All Q intervals include zero. Their union within each P cell is one interval."""
    def __init__(self,boxes):
        self.axes=[np.unique(np.r_[boxes[:,i],boxes[:,i+3]]) for i in (0,1)]
        shape=tuple(max(0,len(a)-1) for a in self.axes)
        self.lower=np.full(shape,np.inf)
        self.upper=np.full(shape,-np.inf)
        for a,b,lo,c,d,hi in boxes[:,:6]:
            i,j=self.axes[0].searchsorted([a,c]);k,l=self.axes[1].searchsorted([b,d])
            self.lower[i:j,k:l]=np.minimum(self.lower[i:j,k:l],lo)
            self.upper[i:j,k:l]=np.maximum(self.upper[i:j,k:l],hi)

    def point(self,x):
        options=[]
        for axis,value in zip(self.axes,x[:2]):
            if not len(axis) or value<axis[0] or value>axis[-1]:return False
            j=int(axis.searchsorted(value,side="left"))
            choices=[]
            if j:choices.append(j-1)
            if j<len(axis)-1 and value==axis[j]:choices.append(j)
            options.append(choices)
        return any(self.lower[i,k]<=x[2]<=self.upper[i,k] for i in options[0] for k in options[1])

def run(levels=LEVELS,prefix=""):
    state=external_state("M4",168)
    old=pd.read_csv(OUT/"expanded_reference_points.csv").query("depth==13").sort_values("sample")
    q=old[["P_A_kW","P_B_kW","Q_kvar"]].to_numpy()*1e3
    truth=old.reference.to_numpy(dtype=bool)
    fresh=ROOT_LOW+(ROOT_HIGH-ROOT_LOW)*qmc.Sobol(3,scramble=True,seed=391703).random_base2(9)
    oracle=PointReplay(state)
    observed=np.array([oracle.allowed(*p) for p in fresh])
    q=np.vstack((q,fresh)); truth=np.r_[truth,observed]
    ray=pd.read_csv(OUT/"layer_direction_error.csv").query("depth==13").sort_values("angle")
    origin=np.array([155e3,145e3,0.])
    # Intersect the root with the analytic per-terminal rating first.
    limit=state.terminal_kw_limit*1000.
    low=np.r_[np.maximum(ROOT_LOW[:2],-limit),0.]
    high=np.r_[np.minimum(ROOT_HIGH[:2],limit),0.]
    pending=[Tile(low,high)]
    boxes=[];rows=[];rays=[];audits=[];decisions=[];t_spent=0.;checked=0;previous=None
    for depth in range(max(levels)+1):
        tic=perf_counter()
        children=[]
        for cell in pending:
            cert=evaluate(cell,state);checked+=1
            decisions.append((depth,"accepted" if cert["accepted"] else cert["reason"]))
            if cert["accepted"]:
                bound=cert["apparent_VA_upper"]
                radius=np.sqrt(max(0.,(1.25e6*state.voltage_floor)**2-bound**2))
                radius=np.nextafter(max(0.,radius-1.e-7),0.)
                lo=max(ROOT_LOW[2],-radius);hi=min(ROOT_HIGH[2],radius)
                if lo<=hi:
                    boxes.append((*cell.low[:2],lo,*cell.high[:2],hi,depth,cert["decay_lower"],
                                  cert["Tj_upper"],cert["copper_rms_upper"],bound))
            if depth<max(levels):
                # Split only the two power coordinates that enter the implicit branch.
                axis=int(np.argmax(cell.radius[:2]/(ROOT_HIGH-ROOT_LOW)[:2]))
                hl=cell.high.copy();hr=cell.low.copy()
                hl[axis]=hr[axis]=cell.mid[axis]
                children.extend([Tile(cell.low,hl,depth+1),Tile(hr,cell.high,depth+1)])
        pending=children;t_spent+=perf_counter()-tic
        if depth not in levels:continue
        data=np.asarray(boxes).reshape(-1,11);union=CartesianUnion(data[:,:3],data[:,3:6])
        tic=perf_counter();index=PrismIndex(data);t_spent+=perf_counter()-tic
        planar_area=np.diff(index.axes[0])[:,None]*np.diff(index.axes[1])[None,:]
        certified_volume=np.sum(np.maximum(0.,index.upper-index.lower)*planar_area)/np.prod(ROOT_HIGH-ROOT_LOW)
        tic=perf_counter();inside=np.array([index.point(x) for x in q]);usec=(perf_counter()-tic)*1.e6/len(q)
        probe=np.vstack((q,data[::max(1,len(data)//47),:3],data[::max(1,len(data)//47),3:6]))
        if any(index.point(x)!=union.point(x) for x in probe):
            raise ArithmeticError("Indexed search lost a closed prism face")
        if np.any(inside&~truth) or (previous is not None and np.any(previous&~inside)):
            raise ArithmeticError("Independent classifier or refinement nesting contradicted a certificate")
        previous=inside.copy()
        for row in ray.itertuples():
            angle=np.deg2rad(row.angle);d=np.array([np.cos(angle),np.sin(angle),0.])
            seg=union.radial_intervals(origin,d,1.e6)
            inner=seg[0][1]/1000 if seg and seg[0][0]<1.e-6 else 0.
            if inner>row.reference_kW+.002:raise ArithmeticError("Ray exceeds reference")
            rays.append((depth,row.angle,inner,row.reference_kW,row.reference_kW-inner))
        for label,s in (("same 1024",slice(0,len(old))),("new 512",slice(len(old),None))):
            new=inside[s];actual=truth[s]
            rows.append(dict(depth=depth,population=label,tested=len(new),reference=int(actual.sum()),accepted=int(new.sum()),
                false_positive=int((new&~actual).sum()),coverage=100*new.sum()/actual.sum(),boxes=len(boxes),
                volume_fraction=certified_volume,mean_gap_kW=np.mean([a[-1] for a in rays if a[0]==depth]),offline_s=t_spent,query_us=usec,box_tests=checked))
        for index in range(len(q)):audits.append((depth,index,*q[index],bool(inside[index]),bool(truth[index])))
        print(depth,rows[-2],flush=True)
    if not rows:raise ArithmeticError("No certified power prism")
    pd.DataFrame(boxes,columns="lo_a_W lo_b_W lo_Q_var hi_a_W hi_b_W hi_Q_var depth decay_lower_s Tj_upper_C winding_RMS_upper_A active_upper_W".split()).to_csv(OUT/(prefix+"reactive_prism_cells.csv"),index=False)
    counts=pd.DataFrame(decisions,columns=["depth","criterion"]).value_counts().rename("boxes").reset_index()
    counts.sort_values(["depth","criterion"]).to_csv(OUT/(prefix+"reactive_prism_disposition.csv"),index=False)
    pd.DataFrame(rows).to_csv(OUT/(prefix+"reactive_prism_performance.csv"),index=False)
    pd.DataFrame(rays,columns="depth angle inner_kW reference_kW difference_kW".split()).to_csv(OUT/(prefix+"reactive_prism_directions.csv"),index=False)
    pd.DataFrame(audits,columns="depth sample A_W B_W Q_var certified reference".split()).to_csv(OUT/(prefix+"reactive_prism_tests.csv"),index=False)
if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "--all-depths" in sys.argv:run(range(14),"all_depths_")
        else:run()
