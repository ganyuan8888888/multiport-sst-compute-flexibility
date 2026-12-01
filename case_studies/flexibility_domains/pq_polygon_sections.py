"""Faceted inner drawing of numerically searched P–Q sections, retaining disconnected components.

Each strip starts with four-corner feasible cells of the finest computational mesh.
A one-dimensional LP bounds both endpoints of every candidate straight edge in
every intersected cell column. Top and bottom polygons are united geometrically
only after the inside-coverage test. No convex-hull or smoothing operation is used.
"""
from pq_case_inputs import POLICY, result as pq_file, reactive_commands
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, bmat, eye
from shapely.geometry import Polygon,MultiPolygon,GeometryCollection,box,mapping
from shapely.ops import unary_union
from inputs import OUT


def runs(column):
    ix=np.flatnonzero(column)
    if not len(ix):return []
    return [(v[0],v[-1]+1) for v in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1)]


def components(geom):
    if geom.is_empty:return []
    if geom.geom_type=="Polygon":return [geom]
    return [g for g in geom.geoms if g.geom_type=="Polygon" and g.area>1.e-8]


def strips(mask,p,q):
    cells=mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]
    for positive in (False,True):
        side=cells & ((q[:-1]>=0) if positive else (q[1:]<=0))[:,None]
        block=[];previous=[]
        for j in range(len(p)):
            current=runs(side[:,j]) if j<len(p)-1 else []
            same=(len(current)==len(previous) and all(min(i1,k1)>max(i0,k0)
                  for (i0,i1),(k0,k1) in zip(current,previous)))
            if not same:
                for x,l,h in block:
                    yield np.asarray(x),np.asarray(l),np.asarray(h)
                block=[([p[j]],[],[]) for v in current]
            for k,(a,b) in enumerate(current):
                x,l,h=block[k]
                x.append(p[j+1]);l.append(q[a]);h.append(q[b])
            previous=current


def initial_knots(x,low,high,tolerance):
    n=len(x)-1
    low_node=np.r_[low[0],np.maximum(low[:-1],low[1:]),low[-1]]
    high_node=np.r_[high[0],np.minimum(high[:-1],high[1:]),high[-1]]
    knots={0,n}
    pending=[(0,n)]
    while pending:
        left,right=pending.pop()
        if right-left<2:continue
        ids=np.arange(left+1,right)
        w=(x[ids]-x[left])/(x[right]-x[left])
        err=np.maximum(abs(low_node[ids]-(1-w)*low_node[left]-w*low_node[right]),
                       abs(high_node[ids]-(1-w)*high_node[left]-w*high_node[right]))
        worst=int(np.argmax(err))
        if err[worst]>tolerance:
            j=int(ids[worst]);knots.add(j);pending.extend(((left,j),(j,right)))
    for envelope in (low,high):
        switches=np.flatnonzero(np.diff((envelope==0.).astype(int)))+1
        for j in switches:knots.update((max(0,j-1),j,min(n,j+1)))
    return np.array(sorted(knots))


def inscribed_strip(x,low,high,knots):
    # One constraint at each side of every original rectangular cell column.
    coordinate=np.column_stack((x[:-1],x[1:])).ravel()
    i=np.clip(np.searchsorted(x[knots],coordinate,side="right")-1,0,len(knots)-2)
    u=(coordinate-x[knots[i]])/(x[knots[i+1]]-x[knots[i]])
    rows=np.arange(len(coordinate))
    a=coo_matrix((np.r_[1-u,u],(np.tile(rows,2),np.r_[i,i+1])),shape=(len(rows),len(knots))).tocsr()
    ident=eye(len(knots),format="csr")
    limits=bmat([[a,None],[None,-a],[-ident,ident]],format="csr")
    rhs=np.r_[np.repeat(high,2),-np.repeat(low,2),np.zeros(len(knots))]
    dx=np.diff(x[knots])
    quadrature=.5*(np.r_[dx,0.]+np.r_[0.,dx])
    fit=linprog(np.r_[-quadrature,quadrature],A_ub=limits,b_ub=rhs,
                bounds=[(low.min(),high.max())]*(2*len(knots)),method="highs")
    if not fit.success:return None
    hi,lo=np.split(fit.x,2)
    if (a@hi-np.repeat(high,2)).max()>1.e-6 or (np.repeat(low,2)-a@lo).max()>1.e-6:
        raise ArithmeticError("A polygon segment crosses a rejected mesh column")
    pts=np.c_[np.r_[x[knots],x[knots][::-1]],np.r_[hi,lo[::-1]]]
    poly=Polygon(pts)
    if not poly.is_valid:poly=poly.buffer(0)
    return poly


def fit_track(x,low,high,tol):
    original=np.diff(x)@(high-low)
    accepted=None
    for scale in (1.,.6,.33,.17,.08,0.):
        knots=initial_knots(x,low,high,tol*scale)
        candidate=inscribed_strip(x,low,high,knots)
        if candidate is not None:
            accepted=candidate
            relative_target=.93 if original/(x[-1]-x[0])<160. else .975
            if candidate.area>=relative_target*original:break
    if accepted is None or (accepted.is_empty and original>0):
        # A thin changing cell strip may not admit even a continuous positive-width
        # trapezoid. Its component is represented exactly by its numerical cells.
        return unary_union([box(lx,ly,hx,hy) for lx,hx,ly,hy in zip(x[:-1],x[1:],low,high)])
    return accepted


def simplify_linear_ring(x,y,tol=.02):
    pts=[np.array(v) for v in zip(x[:-1],y[:-1])]
    while len(pts)>3:
        remove=[]
        n=len(pts)
        for i,p in enumerate(pts):
            a,b=pts[i-1],pts[(i+1)%n]
            vec=b-a
            distance=abs(np.cross(vec,p-a))/max(np.linalg.norm(vec),1.e-15)
            if distance<tol and np.dot(p-a,p-b)<=0 and (not remove or remove[-1]!=i-1):remove.append(i)
        if not remove:break
        if remove[0]==0 and remove[-1]==n-1:remove.pop()
        if len(pts)-len(remove)<3:break
        pts=[v for i,v in enumerate(pts) if i not in remove]
    return np.array(pts+[pts[0]])


def linearized(poly):
    rings=[simplify_linear_ring(*poly.exterior.xy,tol=1.e-7)]
    rings.extend(simplify_linear_ring(*r.xy,tol=1.e-7) for r in poly.interiors)
    return Polygon(rings[0],rings[1:])


def build(mask,p,q,tol=42.):
    interior=[]
    raw=[]
    for x,low,high in strips(mask,p,q):
        interior.append(fit_track(x,low,high,tol))
        raw.extend(box(x0,y0,x1,y1) for x0,x1,y0,y1 in zip(x[:-1],x[1:],low,high))
    reference=unary_union(raw)
    union=unary_union(interior)
    result=unary_union([linearized(z) for z in components(union)])
    outside=result.difference(reference).area
    if not result.is_valid or outside>1.e-5:
        raise ArithmeticError(f"Polygon outside its accepted mesh cover by {outside} kW kvar")
    return result,reference


def run():
    data=np.load(pq_file("pq_search_2.5kW.npz"))
    p,q=data["p"],data["q"]
    features=[];metrics=[];vertices=[]
    cache={}
    all_regions={}
    all_covers={}
    for cond,mask in zip(data["names"],data["masks"]):
        key=mask.tobytes()
        if key not in cache:cache[key]=build(mask,p,q)
        all_regions[cond],all_covers[cond]=cache[key]
    # Carry every feasible inner polygon into the looser physical cases. Unions
    # preserve feasible corners already found at a tighter budget. Temperature
    # states are different experiments and have no assumed inclusion order.
    order=["Budget 1e-06","Budget 1e-05","Budget 0.0001","Budget 0.001","Budget 0.01","Budget 0.1","Budget 1"]
    for small,large in zip(order,order[1:]):
        all_regions[large]=unary_union((all_regions[large],all_regions[small]))
    all_regions["Electrothermal"]=all_regions["Budget 0.0001"]
    all_regions["Dynamic"]=unary_union((all_regions["Dynamic"],all_regions["Budget 1"]))
    layers=["Dynamic","Static","Service","Rated"]
    for small,large in zip(layers,layers[1:]):
        all_regions[large]=unary_union((all_regions[large],all_regions[small]))
    for cond in data["names"]:
        target=all_covers[cond]
        geo=unary_union([linearized(z) for z in components(all_regions[cond])])
        if geo.difference(target).area>1.e-5:raise ArithmeticError("Nesting inserted area outside the numerical cover")
        parts=components(geo)
        refparts=components(target)
        if len(parts)!=len(refparts):
            raise ArithmeticError(f"Faceting changed a connected component in {cond}")
        count=0
        for j,part in enumerate(parts):
            for h,ring in enumerate([part.exterior,*part.interiors]):
                coords=list(ring.coords)
                for n,(a,b) in enumerate(coords[:-1]):
                    vertices.append((cond,j,h,n,a,b))
                count+=len(coords)-1
        metrics.append((cond,len(parts),sum(len(x.interiors) for x in parts),count,target.area,geo.area,
                        100.*(1.-geo.area/target.area) if target.area else 0.,geo.difference(target).area))
        features.append(dict(type="Feature",properties={"condition":str(cond)},geometry=mapping(geo)))
    (pq_file("pq_piecewise_regions.geojson")).write_text(json.dumps(dict(type="FeatureCollection",features=features)),encoding="utf8")
    pd.DataFrame(metrics,columns=["condition","components","holes","vertices","cell_cover_area","polygon_area",
            "area_removed_percent","area_outside_cells"]).to_csv(pq_file("pq_polygon_audit.csv"),index=False)
    pd.DataFrame(vertices,columns=["condition","component","ring","vertex","P_kW","Q_kvar"]).to_csv(pq_file("pq_polygon_vertices.csv"),index=False)


if __name__=="__main__":
    run()
