"""Resolved job inputs in the plugin's normalized fitting space."""

from pathlib import Path
from functools import lru_cache
import sys, json, numpy as np

SLOTS = ("_top", "_dwn", "_glv", "_sho")


@lru_cache(None)
def manifest():
    return json.loads(Path(sys.argv[1]).read_bytes())


def selected(w=None):
    cfg = manifest()
    if w is not None and w != cfg["profile"]:
        raise ValueError("Unexpected fitting profile")
    return cfg


def layout(w=None):
    return selected(w)["layout"]


def asset(kind):
    return Path(selected()[kind])


def source_model():
    return int(selected()["sourceModel"])


def bank_path(w, slot=None):
    r = selected(w)
    return Path(r["cache"]) / (slot + "-bank.npz") if slot in ("_glv", "_sho") else Path(r["bank"])


def boundary_path():
    return asset("runtime") / "leg_boundaries.py"


def stock_triangles(stock):
    return np.concatenate([p["positions"][p["triangles"]] for s in SLOTS[:2] for p in decode(stock[s])])


def decode(path):
    """Read a captured native body or stock garment, including 4/8 weight formats."""
    import hashlib

    meta = json.loads(Path(path).read_bytes())
    raw = Path(meta["sourcePath"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"].lower():
        raise ValueError(f"Changed source model {path}")
    for mesh in meta["levels"][0]["meshes"]:
        if not mesh["indexCount"]:
            continue

        def channel(usage):
            f = next(q for q in mesh["fields"] if q["usage"] == usage and q["usageIndex"] == 0)
            typ, n = {
                1: ("<f4", 2),
                2: ("<f4", 3),
                3: ("<f4", 4),
                5: ("u1", 4),
                8: ("u1", 4),
                13: ("<f2", 2),
                14: ("<f2", 4),
                17: ("u1", 8),
            }[f["type"]]
            return np.ndarray(
                (mesh["vertexCount"], n), typ, raw, f["offset"], (f["stride"], np.dtype(typ).itemsize)
            )

        b = np.array(mesh["palette"])
        ix = channel(2).astype(int)
        w = channel(1).astype(float)
        ix[w == 0] = 0
        mass = np.zeros((len(w), len(b)))
        np.add.at(mass, (np.arange(len(w))[:, None], ix), w)
        tri = np.frombuffer(raw, "<u2", mesh["indexCount"], mesh["indexOffset"]).reshape(-1, 3).astype(int)
        if np.any(mass[np.unique(tri)].sum(1) == 0):
            raise ValueError("Unweighted native skin or clothing")
        mass /= mass.sum(1, keepdims=True).clip(min=1)
        yield dict(
            positions=channel(0)[:, :3].astype(float) * 1000,
            normals=channel(3)[:, :3].astype(float),
            uv=channel(4)[:, :2].astype(float),
            weights=mass,
            triangles=tri,
            bones=b,
            material=mesh["material"],
            skin="b0001" in mesh["material"],
            mesh=mesh["id"],
        )


def end(w, slot):
    r = selected(w)
    if r:
        path = Path(r["ends"][slot])
        mats = r["matrices"]
    if path.suffix == ".json":
        (part,) = (z for z in decode(path) if z["skin"])
    else:
        with np.load(path) as d:
            part = dict(d)
    if mats:
        from body import sp

        sp.transform(part, mats)
    return part
