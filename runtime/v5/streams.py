"""Pack temporary AF chart donors using the same layout as the body generator."""

import json
from pathlib import Path
import numpy as np
from body_inputs import selected


def write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


def pack(w):
    idx = np.argsort(-w, axis=1, kind="stable")[:, :8]
    mass = np.take_along_axis(w, idx, axis=1)
    if (mass.sum(1) <= 0).any():
        raise ValueError("Unweighted body vertex")
    scaled = mass * 255 / mass.sum(1, keepdims=True)
    vals = np.floor(scaled)
    vals += np.argsort(np.argsort(vals - scaled, axis=1), axis=1) < (255 - vals.sum(1))[:, None]
    return idx.astype("u1"), vals.astype("u1")


def target_reference(root, key, mesh, groups, *, limbs=False):
    # Keep the selected chart's resolved game material.
    layout = Path(selected()["geometry"]) / "_top" / "layout.json"
    material = json.loads(layout.read_bytes())["Material"]
    for slot, region in [("_top", "top"), ("_dwn", "legs")]:
        folder = root / slot
        folder.mkdir(parents=True, exist_ok=True)
        v, idx = np.unique(mesh["triangles"][groups == region].ravel(), return_inverse=True)
        t = idx.reshape(-1, 3)
        p, n, u, w = (mesh[k][v] for k in ["positions", "normals", "uv", "weights"])
        bones = mesh["bones"]
        if len(p) > 65535 or len(bones) > 255:
            raise ValueError("Body reference exceeds address limit")
        ids, mass = pack(w)
        arr = np.zeros((len(p), 28), "u1")
        arr[:, :12] = np.ascontiguousarray(p / 1000, dtype="<f4").view("u1")
        arr[:, 12:20] = mass
        arr[:, 20:] = ids
        bounds = {}
        for i, name in enumerate(bones):
            points = p[w[:, i] > 0] / 1000
            if not len(points):
                points = p / 1000
            bounds[name] = np.r_[points.min(0), 0, points.max(0), 0].tolist()
        # Tangent space follows each render island. Store the game's packed bitangent.
        edges = p[t[:, 1:]] - p[t[:, :1]]
        uv = u[t[:, 1:]] - u[t[:, :1]]
        frame = np.linalg.pinv(uv) @ edges
        axis = np.zeros_like(p)
        tangent = np.zeros_like(p)
        for j in range(3):
            np.add.at(axis, t[:, j], frame[:, 1])
            np.add.at(tangent, t[:, j], frame[:, 0])
        axis -= n * (n * axis).sum(1)[:, None]
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
        attr = np.full((len(p), 24), 255, "u1")
        attr[:, :8] = np.c_[n, np.zeros(len(p))].astype("<f2").view("u1")
        attr[:, 8:11] = np.round(127.5 * (1 + axis)).clip(0, 255)
        attr[:, 11] = 255 * ((np.cross(n, axis) * tangent).sum(1) > 0)
        attr[:, 16:20] = u.astype("<f2").view("u1")
        if key == "female":
            from legacy_skin import skin_streams

            back = u if slot == "_top" and not limbs else None
            t, arr, attr = skin_streams(t, arr, attr, back_uv=back)
        else:
            attr[:, 20:24] = attr[:, 16:20]
        arr.tofile(folder / "positions.bin")
        attr.tofile(folder / "attributes.bin")
        t.astype("<u2").tofile(folder / "indices.bin")
        write(folder / "layout.json", dict(Material=material, Bones=bones.tolist(), Bounds=bounds))
