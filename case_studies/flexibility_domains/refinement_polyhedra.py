"""Local load-admission polytopes verified in two nested adaptive cell unions."""
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from threadpoolctl import threadpool_limits
from polyhedral_admission import CellPartition,SeparatingCuts,historical_metric,verify_without_separating_planes
from inputs import OUT

def run():
    cells=pd.read_csv(OUT/"certified_region_cells.csv").query("state=='M4-s168-recorded' and refinement==11 and accepted")
    store={};rows=[]
    for depth in (10,11):
        g=cells[cells.depth<=depth];lo=g[["low_a_W","low_b_W","low_q_var"]].to_numpy()/1000
        hi=g[["high_a_W","high_b_W","high_q_var"]].to_numpy()/1000
        union=CellPartition(lo,hi)
        cuts=SeparatingCuts(union,historical_metric(union.transform))
        pts=cuts.support_set();local,test=verify_without_separating_planes(pts,union)
        vertices=union.transform.physical(pts);poly=ConvexHull(vertices)
        store[f"v{depth}"]=vertices;store[f"f{depth}"]=poly.simplices
        rows.append((depth,len(g),len(vertices),len(poly.simplices),poly.volume,union.physical_volume,len(test),test[:,-1].max()))
    np.savez_compressed(OUT/"refinement_local_solids.npz",**store)
    pd.DataFrame(rows,columns=["depth","cells","vertices","triangles","local_volume","union_volume","exterior_checks","maximum_radius"]).to_csv(OUT/"refinement_local_solids.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
