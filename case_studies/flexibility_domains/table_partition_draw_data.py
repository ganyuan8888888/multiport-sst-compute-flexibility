"""Project the R4 continuous certificate onto the original rays and local facet windows."""
import numpy as np
import pandas as pd
from inputs import OUT
from issued_certificate_draw_data import verified_local
from r4_partition_coverage import Box, Envelope, ROOT_LOW, ROOT_HIGH, ray_intervals
from region_certificate import external_state
from support_certification import CartesianUnion, PointReplay


def certified_cells(frame):
    return {Box(r.lo_a_W, r.lo_b_W, r.hi_a_W, r.hi_b_W): r.loss_upper_W
            for r in frame.itertuples()}


def conditional_rays(cells, model):
    original = pd.read_csv(OUT / "issued_conditional_support_rays.csv")
    if len(original) != 72 or original[["center_a_kW","center_b_kW"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Missing common origin for the 72 approved directions")
    origin = original[["center_a_kW","center_b_kW"]].iloc[0].to_numpy()*1000.
    window = CartesianUnion(np.array([[2e4,2e4,-4e5]]), np.array([[4.2e5,4.2e5,7e5]]))
    oracle = PointReplay(model.state)
    rows = []
    for item in original.itertuples():
        angle = np.deg2rad(item.angle_deg)
        direction = np.array([np.cos(angle), np.sin(angle)])
        point, step = np.r_[origin,0.], np.r_[direction,0.]
        limit = window.radial_intervals(point, step, 1e6)[0][1]
        pieces = ray_intervals(cells, model, direction, origin, limit)
        length = pieces[0][1] if pieces and pieces[0][0] < 1e-8 else 0.
        ref = item.point_length_kW*1000.
        if not oracle.allowed(*(point + ref*step)) or length > ref + 2.:
            raise ArithmeticError(f"Ray {item.angle_deg:g} conflicts with recorded physical replay")
        ab = (origin + length*direction)/1000.
        fields = {col:getattr(item,col) for col in original.columns}
        fields.update(certified_length_kW=length/1000., certified_a_kW=ab[0],
                      certified_b_kW=ab[1], components=len(pieces))
        rows.append(fields)
    pd.DataFrame(rows).to_csv(OUT / "r4_panel_support_rays.csv", index=False)


def local_faces(layers, model):
    old_layers = np.load(OUT / "refinement_local_solids.npz")
    high = np.load(OUT / "certified_faceted_region.npz")
    meshes, records = {}, []
    for depth, template in ((10,old_layers["v10"]), (11,old_layers["v11"]), (12,high["vertices"])):
        boxes = layers[depth]
        prisms = []
        for box, loss in boxes.items():
            worst = max(abs(box.a+box.b+model.state.p3), abs(box.c+box.d+model.state.p3))+loss
            radius_sq = (model.smax-1e-7)**2-worst**2
            if radius_sq <= 0:
                continue
            radius = np.nextafter(np.sqrt(radius_sq), 0.)
            prisms.append((box.a, box.b, max(ROOT_LOW[2],-radius), box.c, box.d, min(ROOT_HIGH[2],radius)))
        v,f,scale,vol = verified_local(pd.DataFrame(prisms),template)
        meshes[f"v{depth}"],meshes[f"f{depth}"] = v,f
        records.append((depth,len(boxes),len(v),len(f),scale,vol))
    np.savez_compressed(OUT / "r4_panel_local_prism_facets.npz", **meshes)
    pd.DataFrame(records,columns="depth cells vertices triangles scale poly_volume_kW2_kvar".split()).to_csv(
        OUT / "r4_panel_local_prism_facets.csv",index=False)


def run():
    source = pd.read_csv(OUT / "r4_partition_cells.csv")
    model = Envelope(external_state("M4",168))
    layers = {10:certified_cells(source[source.level=="medium"]),12:certified_cells(source[source.level=="high"])}
    proof = pd.read_csv(OUT / "r4_partition_proofs.csv").query("scope=='expanded' and depth==11")
    model.proof.update(certified_cells(proof))
    layers[11] = {child:min(loss,model.certify(child,11))
                  for parent,loss in layers[10].items() for child in parent.halves()}
    if any(len(nodes) != 2**depth for depth,nodes in layers.items()):
        raise ValueError("Missing R4 cells at one of the displayed depths")
    conditional_rays(layers[12],model)
    local_faces(layers,model)


if __name__ == "__main__":
    run()
