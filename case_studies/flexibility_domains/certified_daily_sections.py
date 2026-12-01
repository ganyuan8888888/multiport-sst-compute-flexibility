"""Cross-sections in the Port A/Port B plane and daily 1-D slices of the same certification tree."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from shapely.geometry import box,mapping
from shapely.ops import unary_union
from threadpoolctl import threadpool_limits
from inputs import OUT
from region_certificate import Tile,external_state,evaluate,partition
from pq_case_inputs import scheduled_day, POLICY,ISSUED,result as target_file
from support_certification import PointReplay,CartesianUnion

PA=np.arange(-40.,471.,5.)
Q_CUT=700000.
ROOT=Tile(np.array([20000.,20000.,-4.e5]),np.array([420000.,420000.,7e5]))
def cut_at(slot):
    day=scheduled_day()
    state=external_state(POLICY,slot,pre_event=ISSUED)
    oracle=PointReplay(state)
    pb=(day["load"][slot,1]-day["battery"][slot,1])*1000.
    standing=day["load"][slot,0]-day["battery"][slot,0]
    base=ROOT.high-ROOT.low
    mask=np.array([oracle.allowed(p*1000,pb,Q_CUT) for p in PA]) if PA[0]*1000.<=pb<=PA[-1]*1000. else np.zeros(len(PA),bool)
    inner=np.zeros(len(PA),bool)
    queue=[ROOT]
    while queue:
        cell=queue.pop()
        if not (cell.low[1]<=pb<=cell.high[1] and cell.low[2]<=Q_CUT<=cell.high[2]):continue
        ok=evaluate(cell,state)["accepted"]
        if ok:
            inner|=(PA*1000.>=cell.low[0])&(PA*1000.<=cell.high[0])
        elif cell.depth<11:
            queue.extend(cell.children(base))
    if np.any(inner&~mask):raise ArithmeticError("Certified interval failed independent point replay")
    return slot,standing,pb/1000.,mask,inner

@lru_cache(maxsize=1)
def target_oracle():return PointReplay(external_state(POLICY,168,pre_event=ISSUED))
def target_row(pb):
    oracle=target_oracle()
    result=[oracle.quantities(p*1000.,pb*1000.) for p in PA]
    return [[bool(oracle.state.recovered and np.all(r[0]>=0.) and q<=r[1]) for r in result] for q in (0.,Q_CUT)]

def run():
    with ProcessPoolExecutor(5) as workers:
        high=np.array(list(workers.map(target_row,PA,chunksize=4)))
        daily=list(workers.map(cut_at,range(0,288,6),chunksize=2))
    base=high[:,0,:];high=high[:,1,:]
    def cover(field):
        cells=field[:-1,:-1]&field[1:,:-1]&field[:-1,1:]&field[1:,1:]
        return unary_union([box(PA[j],PA[i],PA[j+1],PA[i+1]) for i,j in np.argwhere(cells)])
    reference=cover(high)
    if ISSUED:
        leaves=partition(ROOT,external_state(POLICY,168,pre_event=True),11)
        accepted=[cell for cell,record in leaves if record["accepted"]]
        v=CartesianUnion(np.array([c.low for c in accepted]).reshape(-1,3),
                         np.array([c.high for c in accepted]).reshape(-1,3))
    else:
        logs=pd.read_csv(OUT/"certified_region_cells.csv")
        v=CartesianUnion.from_frame(logs[(logs.refinement==11)&(logs.state=="M4-s168-recorded")])
    lo,hi=v.section(2,Q_CUT)
    inner=unary_union([box(*np.r_[l,h]/1000) for l,h in zip(lo,hi)])
    grid=np.stack(np.meshgrid(PA*1000.,PA*1000.,[Q_CUT]),axis=-1).reshape(-1,3)
    adm=np.zeros(len(grid),bool)
    for l,h in zip(v.low,v.high):adm|=np.all((grid>=l)&(grid<=h),axis=-1)
    if np.any(adm.reshape(high.shape)&~high):raise ArithmeticError("Accepted tree contains a failed reference node")
    rows=[]
    for name,g in (("Reference",reference),("Certified",inner),("Reference zero",cover(base)),("Certified zero",unary_union([box(*np.r_[l,h]/1000.) for l,h in zip(*v.section(2,0.))]))):
        rows.append(dict(type="Feature",properties={"condition":name},geometry=mapping(g)))
    target_file("certified_port_plane.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=rows)),encoding="utf8")
    slot,sched,b,plain,cert=zip(*daily)
    np.savez_compressed(target_file("certified_port_day.npz"),p=PA,slots=slot,schedule=sched,port_B=b,
                        masks=np.stack((plain,cert),axis=1),names=["Point replay","Certified"])
    pd.DataFrame([(len(PA)**2,high.sum(),adm.sum(),reference.area,inner.area,np.sum(np.array(cert)&~np.array(plain)))],
                 columns=["grid_points","reference_points","certified_points","cell_cover_kW2","certified_kW2","daily_false_positives"]).to_csv(target_file("certified_port_check.csv"),index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
