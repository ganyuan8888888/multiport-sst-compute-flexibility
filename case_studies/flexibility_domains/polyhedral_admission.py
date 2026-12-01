"""Construct and independently check a faceted inner set of a nonconvex certified cell union.

All feasibility predicates operate in the original (P_A,P_B,Q) coordinates. The enclosed set is
a subset of the interval-certified union. A support-direction hull reduces the number of displayed
vertices while preserving inclusion. Normalization is exclusively a conditioned coordinate change.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linprog,minimize
from scipy.spatial import ConvexHull,HalfspaceIntersection
from scipy.ndimage import distance_transform_edt
from threadpoolctl import threadpool_limits
from inputs import OUT

@dataclass(frozen=True)
class Normalization:
    origin: np.ndarray
    extent: np.ndarray

    @classmethod
    def fit(cls,low,high):
        lo=low.min(axis=0)
        hi=high.max(axis=0)
        if np.any(hi<=lo):raise ValueError("A full-dimensional cell complex is required.")
        return cls(lo,hi-lo)

    def coordinates(self,p):
        return (np.asarray(p)-self.origin)/self.extent

    def physical(self,u):
        return self.origin+self.extent*np.asarray(u)

@dataclass(frozen=True)
class UniformCell:
    index: tuple
    low: np.ndarray
    high: np.ndarray

class CellPartition:
    def __init__(self,lo,hi):
        self.transform=Normalization.fit(lo,hi)
        low=self.transform.coordinates(lo)
        high=self.transform.coordinates(hi)
        self.edges=[np.unique(np.r_[low[:,i],high[:,i]]) for i in range(3)]
        self.shape=tuple(len(e)-1 for e in self.edges)
        self.occupied=np.zeros(self.shape,dtype=bool)
        for u,v in zip(low,high):
            ix=tuple(slice(np.searchsorted(e,a),np.searchsorted(e,b)) for e,a,b in zip(self.edges,u,v))
            if self.occupied[ix].any():raise ArithmeticError("Certified terminal tiles must have disjoint interiors.")
            self.occupied[ix]=True
        self.widths=[np.diff(e) for e in self.edges]
        self.weights=np.einsum("i,j,k->ijk",*self.widths)
        self.volume=np.sum(self.weights[self.occupied])
        self.physical_volume=self.volume*np.prod(self.transform.extent)
        if not np.isclose(self.physical_volume,np.prod(hi-lo,axis=1).sum(),rtol=1e-10):
            raise ArithmeticError("The occupancy complex failed its volume identity.")

    def cells(self,occupied):
        for row in np.argwhere(self.occupied==occupied):
            k=tuple(row)
            low=np.array([e[j] for e,j in zip(self.edges,k)])
            high=np.array([e[j+1] for e,j in zip(self.edges,k)])
            yield UniformCell(k,low,high)

    def interior_anchor(self):
        # Choose the center of the most insulated occupied voxel in normalized coordinates.
        # The validation below uses exact vertices independent of this selection heuristic.
        padded=np.pad(self.occupied,1,constant_values=False)
        radial=distance_transform_edt(padded,sampling=[np.median(x) for x in self.widths])[1:-1,1:-1,1:-1]
        centers=[(e[1:]+e[:-1])*.5 for e in self.edges]
        coordinates=np.stack(np.meshgrid(*centers,indexing="ij"),axis=-1)
        preferred=np.average(coordinates[self.occupied],weights=self.weights[self.occupied],axis=0)
        score=radial-1e-3*np.linalg.norm(coordinates-preferred,axis=-1)
        idx=np.unravel_index(np.argmax(score),self.shape)
        if not self.occupied[idx]:raise ArithmeticError("Anchor is external.")
        return coordinates[idx]

    def contains_vertices(self,points,tol=1e-8):
        for p in points:
            if np.any(p<-tol) or np.any(p>1+tol):return False
            # On a face, either adjacent closed accepted cell suffices.
            candidates=[np.flatnonzero((e[:-1]<=p[i]+tol)&(e[1:]>=p[i]-tol)) for i,e in enumerate(self.edges)]
            if not any(self.occupied[ix] for ix in product(*candidates)):return False
        return True

def historical_metric(transform):
    # Mahalanobis metric of scheduled three-port operating changes with a diagonal width floor.
    ensemble=[]
    for m in ("M1","M2","M3","M4"):
        d=np.load(OUT/f"day_{m}.npz")
        net=d["load"]-d["battery"]
        record=np.column_stack((net[:,0],net[:,1],d["q"]))
        ensemble.extend(np.diff(transform.coordinates(record),axis=0))
    cov=np.cov(np.asarray(ensemble).T)
    D=np.sqrt(np.diag(cov))
    corr=cov/D[:,None]/D[None,:]
    return np.linalg.inv(.55*corr+.45*np.eye(3))

def metric_projection(anchor,cell,metric):
    # Enumerate which coordinates are at a lower bound, interior, or at an upper bound.
    # The minimizer of a positive definite quadratic on a box has one of these active sets.
    best=np.inf
    nearest=None
    for statuses in product((-1,0,1),repeat=3):
        status=np.asarray(statuses)
        fixed=status!=0
        z=anchor.copy()
        z[status<0]=cell.low[status<0]
        z[status>0]=cell.high[status>0]
        free=~fixed
        if free.any() and fixed.any():
            rhs=metric[np.ix_(free,fixed)]@(z[fixed]-anchor[fixed])
            z[free]=anchor[free]-np.linalg.solve(metric[np.ix_(free,free)],rhs)
        if np.any(z<cell.low-1e-12) or np.any(z>cell.high+1e-12):continue
        v=z-anchor
        value=float(v@metric@v)
        if value<best:nearest=z;best=value
    if nearest is None or best<1e-16:raise ArithmeticError("Anchor must be separated from every external cell.")
    return nearest

class SeparatingCuts:
    def __init__(self,partition,metric):
        self.partition=partition
        self.anchor=partition.interior_anchor()
        self.metric=metric
        self.normals=[]
        self.offsets=[]
        self.forbidden=list(partition.cells(False))
        for cell in self.forbidden:
            point=metric_projection(self.anchor,cell,metric)
            normal=metric@(point-self.anchor)
            normal/=np.linalg.norm(normal)
            closest=np.where(normal>=0,cell.low,cell.high)
            min_box=float(normal@closest)
            if abs(normal@point-min_box)>5e-10:raise ArithmeticError("Projection did not support the excluded box.")
            self.normals.append(normal)
            self.offsets.append(min_box)
        identity=np.eye(3)
        full_A=np.vstack((self.normals,identity,-identity))
        full_b=np.r_[self.offsets,np.ones(3),np.zeros(3)]
        unique=np.unique(np.round(np.c_[full_A,full_b],12),axis=0,return_index=True)[1]
        self.A=full_A[unique];self.b=full_b[unique]
        residual=self.b-self.A@self.anchor
        if residual.min()<1e-10:raise ArithmeticError("No strict initial point for the certified polyhedron.")
        solution=HalfspaceIntersection(np.c_[self.A,-self.b],self.anchor)
        self.candidates=solution.intersections
        if np.min(self.b[:,None]-self.A@self.candidates.T)<-2e-8:
            raise ArithmeticError("Halfspace vertices violate a separating cut.")

    def support_set(self):
        # Use axis, face-diagonal and body-diagonal supports; all directions are selected beforehand.
        dirs=[np.array(v,float) for v in product((-1,0,1),repeat=3) if any(v)]
        chosen=[]
        for d in dirs:
            score=self.candidates@d
            face=np.flatnonzero(score>=score.max()-5e-10)
            # For a tied supporting face use its barycenter, which belongs to the closed polyhedron.
            chosen.append(self.candidates[face].mean(axis=0))
        points=np.unique(np.round(chosen,11),axis=0)
        found=ConvexHull(points)
        return points[found.vertices]

def verify_without_separating_planes(points,partition):
    # A strictly positive radius gives an open intersection between a forbidden voxel and the
    # hull. Touching an excluded cell only along an accepted cell's facet is permitted.
    hull=ConvexHull(points)
    A=hull.equations[:,:3];b=-hull.equations[:,3]
    radius=np.linalg.norm(A,axis=1)
    rows=[]
    eye=np.eye(3)
    for cell in partition.cells(False):
        C=np.vstack((A,eye,-eye));d=np.r_[b,cell.high,-cell.low]
        coeff=np.c_[C,np.r_[radius,np.ones(6)]]
        lp=linprog([0.,0.,0.,-1.],A_ub=coeff,b_ub=d,bounds=[(None,None)]*3+[(None,None)],method="highs")
        if not lp.success:raise ArithmeticError("Independent hull-box intersection LP did not converge.")
        radial=float(lp.x[3]);rows.append((*cell.index,radial))
        if radial>1.e-8:raise ArithmeticError("A faceted admission region entered a forbidden cell.")
    if not partition.contains_vertices(points):raise ArithmeticError("A displayed support vertex is external.")
    if hull.volume>partition.volume*(1.+1e-8):raise ArithmeticError("Faceted region exceeds the certified volume.")
    return hull,np.array(rows)

def study_polyhedron():
    data=pd.read_csv(OUT/"certified_region_cells.csv").query("state=='M4-s168-recorded' and refinement==11 and accepted")
    low=data[["low_a_W","low_b_W","low_q_var"]].to_numpy()/1000.
    high=data[["high_a_W","high_b_W","high_q_var"]].to_numpy()/1000.
    partition=CellPartition(low,high)
    separators=SeparatingCuts(partition,historical_metric(partition.transform))
    verts=separators.support_set()
    hull,checks=verify_without_separating_planes(verts,partition)
    mapped=partition.transform.physical(verts)
    solid=ConvexHull(mapped)
    keep=solid.simplices
    if not np.isclose(partition.transform.extent.prod()*hull.volume,solid.volume,rtol=1e-9):
        raise ArithmeticError("Numerical hull volume is inconsistent under the coordinate transformation.")
    np.savez_compressed(OUT/"certified_faceted_region.npz",vertices=mapped,faces=keep,anchor=partition.transform.physical(separators.anchor),
                        equations=solid.equations,normalized_A=separators.A,normalized_b=separators.b,normalized_vertices=verts,
                        union_volume=partition.physical_volume,region_volume=solid.volume,separation_checks=checks)
    summary=dict(certified_tiles=len(data),original_volume=partition.physical_volume,inner_volume=solid.volume,
                 volume_fraction=solid.volume/partition.physical_volume,candidate_vertices=len(separators.candidates),
                 support_vertices=len(verts),triangles=len(keep),outside_cells=len(checks),maximum_intersection_radius=checks[:,3].max())
    pd.DataFrame([summary]).to_csv(OUT/"certified_faceted_region_audit.csv",index=False)
    print(summary,flush=True)
if __name__=="__main__":
    with threadpool_limits(1):study_polyhedron()
