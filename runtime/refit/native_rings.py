"""Paired sections on independent native bodies in millimetres."""
import numpy as np
from v4_body_rings import (build_body_guides, add_shoulder_rings, orient_rings,
                           add_upper_breast_rings)


def sections(triangles):
    v = np.ascontiguousarray(triangles, dtype=float).reshape(-1,3)
    t = np.arange(len(v)).reshape(-1,3)
    if not len(t) or not np.isfinite(v).all():
        raise ValueError('Missing or invalid native body surface')
    # Each invocation only sees one surface. Existing section routines also
    # return a transferred copy, which is deliberately unused here.
    g, ledger = build_body_guides(v,v,t)
    g, extra = add_shoulder_rings(g,v,v,t,10)
    ledger.update(extra)
    g, ledger = orient_rings(g,ledger,v,v,t,'both')
    for pitch in (32,-18):
        g, ledger = add_upper_breast_rings(g,ledger,v,v,t,pitch)
    stations = g['source'][:,:,1].mean(1)
    for name in np.unique(g['branch']):
        entry = ledger[name]
        for field in ('accepted_axis_stations_mm','center_height_mm'):
            if field in entry:
                stations[g['branch']==name] = entry[field]
                break
    keys = [(str(name),round(float(h),3)) for name,h in zip(g['branch'],stations)]
    if len(set(keys)) != len(keys):
        raise ValueError('Ambiguous ring stations')
    return g,dict(zip(keys,range(len(keys))))


def build_native_rings(source_triangles,target_triangles):
    a,left = sections(source_triangles)
    b,right = sections(target_triangles)
    common = [key for key in left if key in right]
    branches = {name for name,h in common}
    missing = {name for name,h in left.keys() | right.keys()} - branches
    if missing:
        raise ValueError(f'No common native sections for {sorted(missing)}')
    src = [left[key] for key in common]
    dst = [right[key] for key in common]
    return dict(source=a['source'][src],target=b['source'][dst],
                source_face=a['source_face'][src],source_barycentric=a['source_barycentric'][src],
                target_face=b['source_face'][dst],target_barycentric=b['source_barycentric'][dst],
                branch=a['branch'][src],oriented_axis=a['oriented_axis'][src],
                station=np.array([h for name,h in common]))

def from_native(native, original):
    target=[]
    for slot in ('_top','_dwn'):
        body=native[slot]
        points={v['vertex']:v['position'] for v in body['vertices']}
        target.extend(points[i] for i in body['indices'])
    return build_native_rings(original,np.array(target,dtype=float).reshape(-1,3,3)*1000.)


def prepare_rings(config, atlas):
    """Use complete stock sections for rings and resolve ambiguous skin cuts separately."""
    import json
    from pathlib import Path
    from reference_surface import load_snapshot, field
    from uv_clearance import CoverageSurface

    path = Path(config["bodyAtlas"]).with_name("native-bodies.json")
    native = json.loads(path.read_text(encoding="utf-8-sig"))
    faces = native["ringReference"]
    stock = np.asarray([f["position"] for f in faces], float)
    mask = np.asarray([f["skin"] for f in faces], bool)
    uv = np.asarray([f["uv"] for f in faces if f["skin"]], float)
    _, data, meshes = load_snapshot(config["snapshot"])
    skin, charts = [], []
    for mesh in meshes:
        if "b0001" not in Path(mesh["material"]).name.lower():
            continue
        ids = np.frombuffer(data, "<u2", mesh["indexCount"], mesh["indexOffset"]).reshape(-1, 3)
        skin.append(field(data, mesh, 0)[ids, :3] * 1000)
        charts.append(field(data, mesh, 4)[ids, :2])
    geometry = np.concatenate(skin) if skin else np.empty((0, 3, 3))
    chart = np.concatenate(charts) if charts else np.empty((0, 3, 2))
    # Rings use torso/legs only. Test original penetration against matching
    # vanilla extremities too, without treating their separate UVs as missing skin.
    limbs = native.get("sourceContactExtras", [])
    surface = stock[mask]
    if limbs:
        surface = np.concatenate((surface, np.asarray(limbs, dtype=float)))
    atlas["vanilla"] = CoverageSurface(
        surface, uv, geometry, chart, full_reference=stock,
        enclosure=atlas["mappedPosition"][atlas["bodyTriangles"]])
    return from_native(native, stock)
