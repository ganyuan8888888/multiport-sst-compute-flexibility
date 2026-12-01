"""Verify displayed pressure classes and local facets against the current certified prism union."""
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from inputs import OUT
from reactive_prism_certificate import PrismIndex

# Bounds of the accepted publication projection in kW and kvar.
VIEW_LOW=np.array([60.,0.,-500.])
VIEW_HIGH=np.array([440.,220.,800.])

def intersects_xy(vertices,x0,x1,y0,y1):
    """Separating-axis test of a convex footprint against the interior of each XY cell."""
    footprint=ConvexHull(vertices[:,:2])
    active=(x1>vertices[:,0].min())&(x0<vertices[:,0].max())&(y1>vertices[:,1].min())&(y0<vertices[:,1].max())
    for a,b,c in footprint.equations:
        least=a*(x0 if a>=0 else x1)+b*(y0 if b>=0 else y1)+c
        active &= least<1e-11
    return active

def verified_local(cells,template):
    data=cells.iloc[:,:6].to_numpy()/1000.
    index=PrismIndex(data)
    x,y=index.axes
    x0,x1=x[:-1,None],x[1:,None]
    y0,y1=y[None,:-1],y[None,1:]
    origin=template.mean(axis=0)
    def admitted(scale):
        vertices=origin+scale*(template-origin)
        if np.any(vertices<VIEW_LOW) or np.any(vertices>VIEW_HIGH):return False
        if vertices[:,0].min()<x[0] or vertices[:,0].max()>x[-1] or vertices[:,1].min()<y[0] or vertices[:,1].max()>y[-1]:return False
        use=intersects_xy(vertices,x0,x1,y0,y1)
        # Conservative continuous containment, using the most extreme Q in the entire hull.
        return bool(use.any() and np.all(index.lower[use]<=vertices[:,2].min()) and np.all(index.upper[use]>=vertices[:,2].max()))
    lo,hi=.0001,1.
    if not admitted(lo):raise ArithmeticError("No certified prism at the archived witness centre")
    while admitted(hi):hi*=2.
    for _ in range(48):
        mid=.5*(lo+hi)
        if admitted(mid):lo=mid
        else:hi=mid
    vertices=origin+(lo*(1-1e-10))*(template-origin)
    if not admitted(lo*(1-1e-10)):raise ArithmeticError("Uncertified local drawing")
    hull=ConvexHull(vertices)
    return vertices,hull.simplices,lo,hull.volume

def run():
    old=pd.read_csv(OUT/"pressure_physical_coordinates.csv")
    tests=pd.read_csv(OUT/"reactive_prism_tests.csv")
    fresh=tests[(tests.depth==tests.depth.max()) & (tests['sample']<len(old))].sort_values('sample')
    d=old.merge(fresh,on='sample',validate='one_to_one',suffixes=('_prior',''))
    if len(d)!=1024 or not (d.reference_prior==d.reference).all() or not np.allclose(d.Q_kvar*1000,d.Q_var):
        raise ArithmeticError("Independent operating point or physical classifier changed")
    out=d[list(old.columns)]
    out.to_csv(OUT/"issued_pressure_classes.csv",index=False)
    cells=pd.read_csv(OUT/"reactive_prism_cells.csv")
    old_local=np.load(OUT/"refinement_local_solids.npz")
    previous=np.load(OUT/"certified_faceted_region.npz")
    store={};details=[]
    for depth,template in ((10,old_local['v10']),(11,old_local['v11']),(12,previous['vertices'])):
        active=cells[cells.depth<=depth]
        v,f,scale,vol=verified_local(active,template)
        store[f"v{depth}"]=v;store[f"f{depth}"]=f
        details.append((depth,len(active),len(v),len(f),scale,vol))
    np.savez_compressed(OUT/"issued_local_prism_facets.npz",**store)
    pd.DataFrame(details,columns="depth cells vertices triangles scale poly_volume_kW2_kvar".split()).to_csv(OUT/"issued_local_prism_facets.csv",index=False)
if __name__=="__main__":run()
