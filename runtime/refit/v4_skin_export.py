"""Emit UV-clipped fitting skin only for registered vanilla skin draws."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_af_bases import closest_surface
from zone_binding import skin_uv


def registered(pos, uv, faces):
    stock = [f for f in faces if f["skin"]]
    xyz = np.asarray([f["position"] for f in stock])
    chart = np.asarray([f["uv"] for f in stock])
    choices = cKDTree(xyz.mean(1)).query_ball_point(pos.mean(1), .01)
    for i, candidates in enumerate(choices):
        for j in candidates:
            for shift in range(3):
                order = (np.arange(3) + shift) % 3
                if (np.linalg.norm(pos[i] - xyz[j, order], axis=1).max() <= .01
                        and np.max(abs(uv[i] - chart[j, order])) < .00001):
                    return True
    return False


def project_uv(points, triangles):
    def lift(x):
        return np.concatenate((x, np.zeros(x.shape[:-1] + (1,))), axis=-1)
    valid = np.flatnonzero(abs(np.linalg.det(triangles[:, 1:] - triangles[:, :1])) > 1.e-14)
    _, face, bary = closest_surface(lift(points), lift(triangles[valid]))
    return valid[face], bary


def replace_skin(payload, cfg, slot, high, low, atlas, af):
    # Separate skin draws can have independent visibility or shader semantics.
    draws = [d for d in payload["meshes"] if d["skin"]]
    if len(draws) != 1 or slot not in ("_top", "_dwn"):
        return dict(replaced=False, reason="no single supported skin draw")
    draw = draws[0]
    mid = draw["mesh"]
    source = np.flatnonzero(high["sourceMesh"] == mid)
    pos, uv = high["sourcePosition"][source], high["sourceUv"][source]
    native = json.loads(Path(cfg["bodyAtlas"]).with_name("native-bodies.json").read_text())
    if not registered(pos, uv, native["ringReference"]):
        return dict(replaced=False, reason="custom skin")
    cloth_ids = low["triangles"][low["sourcePart"] != mid]
    if not len(cloth_ids):
        return dict(replaced=False, reason="no cloth")
    from uv_fitting_skin import cut_fitting_skin
    cloth = low["position"][cloth_ids]
    region = "top" if slot == "_top" else "legs"
    use = np.flatnonzero(atlas["bodyRegion"] == region)
    idx = atlas["bodyTriangles"][use]
    p = atlas["targetPosition"][idx]
    chart = atlas["alignedUv"][use]
    face_normals = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    normals = np.zeros_like(atlas["targetPosition"])
    for j in range(3):
        np.add.at(normals, idx[:, j], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-12)
    mask = skin_uv(uv, pos, cfg["skinUvConvention"])
    prior = low["position"][low["triangles"][low["sourcePart"] == mid]]
    cut = cut_fitting_skin(mask, chart, p, normals[idx], af["uv"][use], cloth, prior=prior,
        removable=(np.isin(low["nativeSubmesh"][low["sourcePart"] != mid], cfg["removable"])
                   if cfg.get("removable") else None))
    parent, bc = cut["parent"], cut["bary"]
    points = cut["position"]
    # Attribute masks belong to the native triangle covering the new face.
    # Shape deltas instead follow each shared corner's source address.
    aligned = bc @ chart[parent]
    owner, _ = project_uv(aligned.mean(1), mask)
    sub = high["sourceSubmesh"][source]
    if set(sub[owner]) != set(sub):
        return dict(replaced=False, reason="native visibility region would be lost")
    distinct, inv = np.unique(aligned.reshape(-1, 2), axis=0, return_inverse=True)
    face, bary = project_uv(distinct, mask)
    inv = inv.reshape(-1, 3)
    native_face = face[inv]
    shaped = (high["sourceShapeFace"][source[native_face]] >= 0).any(1)
    if np.any(high["sourceShapeFace"][source] >= 0) and not shaped.any():
        return dict(replaced=False, reason="native shape would be lost")
    # The fitting meshes share waist addresses but compute one-sided normals.
    # Use the same canonical top row as pinned garment vertices on either side.
    # Never snap a newly interpolated UV-cut corner to an adjacent boundary point.
    if native.get("sourceInterfaces"):
        from waist_interface import Waist
        waist = Waist(native, af)
        distance, address = cKDTree(waist.positions).query(points)
        pinned = (distance <= .002) & (bc.max(axis=2) >= 1. - 1.e-10)
        points[pinned] = waist.positions[address[pinned]]
        cut["normal"][pinned] = np.asarray([r["normal"] for r in waist.rows])[address[pinned]]
    _, groups = np.unique(points.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    groups = groups.reshape(-1, 3) + len(high["position"])
    normal = cut["normal"]
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if not np.isfinite(points).all() or not np.all(length > 1.e-9):
        raise ValueError("Invalid cut skin geometry")
    normal /= length
    rows = []
    for i, tri in enumerate(points):
        corners = []
        for k, point in enumerate(tri):
            f = int(native_face[i, k])
            w = bary[inv[i, k]]
            anchor = (w @ pos[f]).tolist()
            corners.append(dict(group=int(groups[i,k]), nativeFace=f, bary=w.tolist(),
                                positionMm=point.tolist(), sourcePositionMm=anchor,
                                sourceBodyAnchorMm=anchor, normal=normal[i,k].tolist(),
                                uv=cut["uv"][i,k].tolist(), afFace=int(use[parent[i]]),
                                afBary=bc[i,k].tolist(), fittingSkin=True))
        rows.append(dict(id=i, submesh=int(sub[owner[i]]), shaped=bool(shaped[i]), corners=corners))
    previous = len(draw["faces"])
    draw["faces"] = rows
    return dict(replaced=True, original=previous, triangles=len(rows))
