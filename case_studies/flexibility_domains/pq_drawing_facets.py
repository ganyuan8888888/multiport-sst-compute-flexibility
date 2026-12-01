"""Conservative, scale-aware facet reduction for the complete operating-region views."""
from pq_case_inputs import POLICY, result as pq_file, reactive_commands
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from shapely.affinity import scale
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union
from pq_polygon_sections import components
from inputs import OUT

def inscribe(component):
    # Compare distances in fractions of the plotted coordinate spans (kW and kvar).
    x0,y0,x1,y1=component.bounds
    sx,sy=max(x1-x0,1.),max(y1-y0,1.)
    normalize=lambda g:scale(g,xfact=1/sx,yfact=1/sy,origin=(x0,y0))
    original=normalize(component)
    remaining=list(component.exterior.coords)[:-1]
    holes=[r.coords[:] for r in component.interiors]
    current=component
    while len(remaining)>6:
        pt=np.array(remaining)
        a,b=np.roll(pt,1,axis=0),np.roll(pt,-1,axis=0)
        areas=np.abs((pt[:,0]-a[:,0])*(b[:,1]-a[:,1])-(pt[:,1]-a[:,1])*(b[:,0]-a[:,0]))*.5
        for j in np.argsort(areas,kind="stable"):
            keep=remaining[:j]+remaining[j+1:]
            proposal=Polygon(keep,holes)
            if not proposal.is_valid or proposal.area<component.area*.982:continue
            if proposal.difference(component).area>1e-7:continue
            if normalize(proposal).hausdorff_distance(original)>.035:continue
            current=proposal;remaining=keep;break
        else:break
    return current

@lru_cache(maxsize=1)
def outlines():
    src=json.loads((pq_file("pq_piecewise_regions.geojson")).read_text(encoding="utf8"))
    original={f["properties"]["condition"]:shape(f["geometry"]) for f in src["features"]}
    slim={k:unary_union([inscribe(g) for g in components(v)]) for k,v in original.items()}
    # Draw the same set for equal feasible masks, and maintain the proven nesting of constraint sets.
    equal=["Budget 0.001","Budget 0.01","Budget 0.1","Budget 1","Dynamic"]
    shared=unary_union([slim[k] for k in equal])
    for k in equal:slim[k]=shared
    for k,h in (("Budget 1e-06","Budget 1e-05"),("Budget 1e-05","Budget 0.0001"),("Budget 0.0001","Dynamic")):
        slim[h]=unary_union([slim[h],slim[k]])
    for k in equal:slim[k]=slim["Dynamic"]
    slim["Electrothermal"]=slim["Budget 0.0001"]
    for k,h in (("Dynamic","Static"),("Static","Service"),("Service","Rated")):
        slim[h]=unary_union([slim[h],slim[k]])
    return original,slim

def export():
    src,slim=outlines();rows=[];features=[]
    for key,g in slim.items():
        old=src[key]
        outside=g.difference(old).area
        if outside>1e-5 or len(components(g))!=len(components(old)):
            raise ArithmeticError("Region topology or containment failed for "+key)
        rows.append((key,len(components(g)),sum(len(p.exterior.coords)-1 for p in components(g)),
                     old.area,g.area,100*(old.area-g.area)/old.area if old.area else 0.,outside))
        features.append(dict(type="Feature",properties={"condition":key},geometry=mapping(g)))
    pd.DataFrame(rows,columns=["condition","components","vertices","original_area","drawn_area",
                 "additional_area_removed_percent","outside_original"]).to_csv(pq_file("pq_display_facet_check.csv"),index=False)
    (pq_file("pq_display_facets.geojson")).write_text(json.dumps(dict(type="FeatureCollection",features=features)),encoding="utf8")

if __name__=="__main__":
    export()
