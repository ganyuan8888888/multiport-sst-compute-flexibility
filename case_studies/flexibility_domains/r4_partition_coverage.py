"""Conditional safety certificates with a power-dependent AFE current cut.

The control partition has depths 0, 10 and 12. Separate interval subdivisions
prove all continuous DC constraints on each cell. The run charges these proofs
to the first level that uses them. No reference classification enters the build.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.linalg import matrix_balance
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from inputs import OUT
from region_certificate import Tile, external_state, evaluate, lower_decay, up
from reactive_prism_certificate import ROOT_LOW, ROOT_HIGH
from support_certification import PointReplay
from requalified_normal import CASES

LEVELS = {0: "coarse", 10: "medium", 12: "high"}
ORIGIN = np.array([155e3, 145e3])
Q_SLICE = 700e3


def weighted_decay(a, radius, target):
    """Positive diagonal scaling of the interval eigenbasis Gershgorin disks."""
    balanced, scale = matrix_balance(a, permute=False)
    s = np.diag(scale)
    r = up(radius * s[None, :] / s[:, None])
    lam, v = np.linalg.eig(balanced)
    inverse = np.linalg.inv(v)
    eps = np.finfo(float).eps
    inv_error = np.linalg.norm(abs(np.eye(len(v)) - inverse @ v) +
                               64*eps*(abs(inverse) @ abs(v)), np.inf)
    if inv_error < .5:
        absinv = up(abs(inverse) + np.linalg.norm(inverse, np.inf)*inv_error/(1-inv_error))
        residual = abs(balanced @ v - v * lam) + 64*eps*(abs(balanced) @ abs(v) + abs(v*lam))
        disk = up(absinv @ up(r @ abs(v) + residual))
        comparison = disk + np.diag(lam.real)
        try:
            weights = np.linalg.solve(-comparison-target*np.eye(len(v)), np.ones(len(v)))
        except np.linalg.LinAlgError:
            weights = np.zeros(len(v))
        if np.all(weights > 0):
            bound = -float(np.max(up(lam.real + up(disk @ weights) / weights)))
            if bound >= target:
                return bound, "weighted eigenvector disks"
    return lower_decay(a, radius, target)


@dataclass(frozen=True)
class Box:
    a: float
    b: float
    c: float
    d: float

    def halves(self):
        if self.c-self.a >= self.d-self.b:
            m = (self.a+self.c)/2
            return Box(self.a,self.b,m,self.d), Box(m,self.b,self.c,self.d)
        m = (self.b+self.d)/2
        return Box(self.a,self.b,self.c,m), Box(self.a,m,self.c,self.d)


class Envelope:
    def __init__(self, state):
        self.state = state
        self.smax = 1.25e6*state.voltage_floor
        self.proof = {}
        self.records = []

    def certify(self, box, depth=0):
        if box in self.proof:
            return self.proof[box]
        cell = Tile(np.array([box.a,box.b,0.]), np.array([box.c,box.d,0.]))
        record = evaluate(cell,self.state,weighted_decay)
        if record["accepted"]:
            p = self.state.p3
            largest = max(abs(box.a+box.b+p),abs(box.c+box.d+p))
            # At Q=0 the existing proof bounds |sum P| plus nonnegative losses.
            loss = float(up(record["apparent_VA_upper"]-largest+1e-7))
            self.records.append((box.a,box.b,box.c,box.d,depth,loss,record["contraction"],
                                 record["decay_lower"],record["Tj_upper"],record["copper_rms_upper"]))
        else:
            if depth >= 18 or not self.state.recovered:
                raise ArithmeticError(f"Unresolved physical cell {box} in {self.state.label}: {record['reason']}")
            loss = max(self.certify(child,depth+1) for child in box.halves())
        self.proof[box] = loss
        return loss

    def allows(self, point, loss):
        p = abs(point[0]+point[1]+self.state.p3)
        return bool(np.hypot(p+loss,point[2]) <= self.smax-1e-7)


class Grid:
    def __init__(self, model, boxes):
        self.model = model
        self.x = np.unique([x for b in boxes for x in (b.a,b.c)])
        self.y = np.unique([y for b in boxes for y in (b.b,b.d)])
        self.loss = np.full((len(self.x)-1,len(self.y)-1),np.inf)
        for box,loss in boxes.items():
            i,k = self.x.searchsorted([box.a,box.c]); j,l = self.y.searchsorted([box.b,box.d])
            self.loss[i:k,j:l] = loss
        if not np.isfinite(self.loss).all():
            raise ArithmeticError("Unproved gap in the operating grid")

    def point(self, p):
        if not (self.x[0] <= p[0] <= self.x[-1] and self.y[0] <= p[1] <= self.y[-1]
                and ROOT_LOW[2] <= p[2] <= ROOT_HIGH[2]):
            return False
        # Both incident closed cells own a point exactly on their common face.
        i0,i1 = self.x.searchsorted(p[0],"left")-1,self.x.searchsorted(p[0],"right")
        j0,j1 = self.y.searchsorted(p[1],"left")-1,self.y.searchsorted(p[1],"right")
        loss = self.loss[max(i0,0):i1,max(j0,0):j1].min()
        return self.model.allows(p, loss)


def ray_intervals(boxes, model, direction, origin, maximum):
    """Connected certified sections along a ray at Q = 0, in watts."""
    intervals=[]
    for b,loss in boxes.items():
        lo,hi=0.,maximum
        for x,v,l,h in zip([*origin,origin.sum()+model.state.p3],
                           [*direction,direction.sum()],[b.a,b.b,-model.smax+loss+1e-7],
                           [b.c,b.d,model.smax-loss-1e-7]):
            if abs(v)<1e-14:
                if not l<=x<=h: hi=-1.
            else:
                a,c=sorted(((l-x)/v,(h-x)/v))
                lo=max(lo,a);hi=min(hi,c)
        if hi>=lo: intervals.append((lo,hi))
    union=[]
    for lo,hi in sorted(intervals):
        if union and lo<=union[-1][1]+1e-8:
            union[-1]=(union[-1][0],max(union[-1][1],hi))
        else:
            union.append((lo,hi))
    return union


def ray_length(boxes, model, direction, origin=ORIGIN):
    sections=ray_intervals(boxes,model,direction,origin,1.e6)
    return sections[0][1]/1000. if sections and sections[0][0]<=1e-8 else 0.


def expanded(depth_names=None, panel_measurement=None):
    levels = LEVELS if depth_names is None else depth_names
    state=external_state("M4",168)
    original=pd.read_csv(OUT/"expanded_reference_points.csv").query("depth==13").sort_values("sample")
    primary=original[["P_A_kW","P_B_kW","Q_kvar"]].to_numpy()*1000.
    fresh=ROOT_LOW+(ROOT_HIGH-ROOT_LOW)*qmc.Sobol(3,scramble=True,seed=391703).random_base2(9)
    sample=np.vstack((primary,fresh))
    rays=pd.read_csv(OUT/"layer_direction_error.csv").query("depth==13").sort_values("angle")
    model=Envelope(state)
    tic=perf_counter()
    limit=1000*state.terminal_kw_limit
    bbox=Box(*np.maximum(ROOT_LOW[:2],-limit),*np.minimum(ROOT_HIGH[:2],limit))
    boxes={bbox:model.certify(bbox)}
    seconds=perf_counter()-tic; summaries=[]; points=[]; directions=[]; cells=[]
    # Reference work is timed separately and never supplies a cell, cut or loss estimate.
    oracle=PointReplay(state)
    truth=np.array([oracle.allowed(*p) for p in sample])
    if not np.array_equal(truth[:len(primary)],original.reference.to_numpy()):
        raise ArithmeticError("Published fixed reference no longer reproduces")
    previous=np.zeros(len(sample),bool)
    for depth in range(max(levels)+1):
        tic=perf_counter()
        if depth:
            boxes={child:min(parent_limit,model.certify(child,depth))
                   for parent,parent_limit in boxes.items() for child in parent.halves()}
        grid=Grid(model,boxes) if depth in levels else None
        seconds+=perf_counter()-tic
        if grid is None:continue
        level=levels[depth]
        tic=perf_counter();inside=np.array([grid.point(p) for p in sample]);us=(perf_counter()-tic)*1e6/len(sample)
        if np.any(inside & ~truth) or np.any(previous & ~inside):
            raise ArithmeticError("Unphysical admission or nonnested refinement")
        previous=inside.copy()
        for r in rays.itertuples():
            angle=np.deg2rad(r.angle)
            inner=ray_length(boxes,model,np.array([np.cos(angle),np.sin(angle)]))
            gap=r.reference_kW-inner
            if gap < -.002:raise ArithmeticError("Certified radial boundary exceeds physical replay")
            directions.append((level,168,r.angle,inner,r.reference_kW,abs(gap)))
        gap=np.mean([r[-1] for r in directions if r[0]==level])
        if panel_measurement is not None:
            panel_measurement(depth, model, boxes, gap, seconds, us, inside[:len(primary)])
        cells.extend((level,168,b.a,b.b,b.c,b.d,loss) for b,loss in boxes.items())
        for label,indices in (("primary",np.arange(len(primary))),("holdout",np.arange(len(primary),len(sample)))):
            ref=truth[indices];admit=inside[indices]
            summaries.append((level,168,label,len(boxes),len(model.proof),len(indices),int(ref.sum()),
                              int(admit.sum()),int(np.sum(admit&~ref)),gap,seconds,us))
            points.extend((level,168,label,int(i),*sample[i],bool(truth[i]),bool(inside[i])) for i in indices)
        print(level,"accepted",inside[:len(primary)].sum(),"of",truth[:len(primary)].sum(),"physical proof checks",len(model.proof),flush=True)
    return summaries,points,directions,cells,[("expanded",168,*x) for x in model.records]


@lru_cache(maxsize=1)
def daily_plan():
    return dict(np.load(OUT/f"day_{CASES['M4']}.npz"))


def section(spec):
    with threadpool_limits(1):
        scope,slot=spec
        state=external_state(CASES["M4"],slot);model=Envelope(state)
        day=daily_plan()
        pa,pb=((day["load"][slot]-day["battery"][slot])*1000.)[:2]
        small=scope=="small"
        grid=np.linspace(pa-5000,pa+5000,81) if small else np.arange(-40000.,470001.,5000.)
        b=Box(grid[0],pb-3500,grid[-1],pb+3500) if small else Box(grid[0],pb,min(grid[-1],1000*state.terminal_kw_limit),pb)
        tic=perf_counter()
        loss=model.certify(b)
        aperture=np.sqrt((model.smax-1e-7)**2-Q_SLICE**2)-loss
        lo=max(b.a,-aperture-state.p3-pb)
        hi=min(b.c,aperture-state.p3-pb)
        seconds=perf_counter()-tic
        oracle=PointReplay(state);truth=np.array([oracle.allowed(v,pb,Q_SLICE) for v in grid])
        tic=perf_counter();inside=np.array([lo<=v<=hi for v in grid]);us=(perf_counter()-tic)*1.e6/len(grid)
        if np.any(inside&~truth) or not truth.any():raise ArithmeticError(f"Section {slot} contradicts replay")
        h=grid[inside];r=grid[truth]
        bounds=[(scope,slot,angle,float(x/1000),float(y/1000),abs(x-y)/1000) for angle,x,y in ((0,h.max(),r.max()),(180,h.min(),r.min()))]
        summary=[(scope,slot,"primary",1,len(model.proof),len(grid),int(truth.sum()),int(inside.sum()),0,
                  np.mean([d[-1] for d in bounds]),seconds,us)]
        points=[(scope,slot,"primary",i,v,pb,Q_SLICE,bool(y),bool(z)) for i,(v,y,z) in enumerate(zip(grid,truth,inside))]
        return summary,points,bounds,[(scope,slot,b.a,b.b,b.c,b.d,loss)],[(scope,slot,*x) for x in model.records]


def run():
    with threadpool_limits(1):
        data=[expanded()]
        tasks=[("small",168)]+[("full",s) for s in range(0,288,6)]
        with ProcessPoolExecutor(4) as pool:
            data.extend(pool.map(section,tasks,chunksize=2))
    files=(("r4_partition_coverage","level slot population cells proof_checks samples reference accepted false_positive gap_kW offline_s online_us"),
           ("r4_partition_points","level slot population sample A_W B_W Q_var reference accepted"),
           ("r4_partition_directions","level slot angle inner_kW reference_kW error_kW"),
           ("r4_partition_cells","level slot lo_a_W lo_b_W hi_a_W hi_b_W loss_upper_W"),
           ("r4_partition_proofs","scope slot lo_a_W lo_b_W hi_a_W hi_b_W depth loss_upper_W contraction decay_lower_s temp_upper_C max_RMS_A"))
    for i,(name,columns) in enumerate(files):
        pd.DataFrame([row for block in data for row in block[i]],columns=columns.split()).to_csv(OUT/(name+".csv"),index=False)


if __name__=="__main__":
    run()
