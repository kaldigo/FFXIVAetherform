import ctypes as ct
from pathlib import Path
import numpy as np
from unbend import unit
from unbend import normal
import v4_deformation as vd


def trace(a, b, points, norm, directions):
    fn = ct.CDLL(str(Path(__file__).with_name("fit_queries.dll").resolve())).views
    P, I = ct.c_void_p, ct.c_int
    fn.argtypes = [P, I, P, I, P, P, I, P, I, P]
    fn.restype = I
    a, b, p, n, d = [np.ascontiguousarray(x, dtype=np.float64) for x in (a, b, points, norm, directions)]
    if (
        a.shape[1:] != (3, 3)
        or b.shape[1:] != (3, 3)
        or p.shape != n.shape
        or p.shape[1:] != (3,)
        or d.shape[1:] != (3,)
    ):
        raise ValueError("Invalid surface rays")
    out = np.empty((len(p), len(d)), np.uint8)
    if fn(
        a.ctypes.data,
        len(a),
        b.ctypes.data,
        len(b),
        p.ctypes.data,
        n.ctypes.data,
        len(p),
        d.ctypes.data,
        len(d),
        out.ctypes.data,
    ):
        raise ValueError("Missing surface rays")
    return out


def visible(ref, stock, query=None):
    cloth = ref["x"][ref["t"][ref["active"]]]
    own = ref["skin_x"][ref["skin_t"]]
    chosen = ref["active"] if query is None else query
    sample_cloth = cloth if query is None else ref["x"][ref["t"][chosen]]
    normals = unit(normal(sample_cloth))
    # Four interior sample points. An isolated line of sight on a grazed
    # edge is insufficient to reclassify a buried cap as an outer layer.
    sample = np.vstack((np.eye(3) * 0.76 + 0.08, np.full(3, 1.0 / 3.0)))
    points = (sample @ sample_cloth).reshape(-1, 3)
    axis = normals.repeat(4, 0)
    half = np.arange(14) * np.pi * (3.0 - np.sqrt(5.0))
    z = (np.arange(14) + 0.5) / 14.0
    radius = np.sqrt(1.0 - z * z)
    sphere = np.c_[np.cos(half) * radius, z, np.sin(half) * radius]
    directions = np.vstack((sphere, -sphere))
    flags = trace(cloth, own if len(own) else cloth, points, axis, directions)
    sight = ((flags == 0) & ((axis @ directions.T) > 0.32)).sum(1)
    alignment = np.einsum("ij,ij->i", axis, vd.surface(points, stock, vd.normals(stock))[-2])
    shown = np.zeros((len(ref["t"]), 4), bool)
    shown[chosen] = ((sight >= 2) & (alignment > 0.24)).reshape(-1, 4)
    return shown


def exposed_zone(q, g, body, ref, stock, method):
    """Find exposed original panels actually struck through after a first fit.

    Only follow authored vertices of the affected panels. A closure across
    the inside of a limb can have its corners on an outer panel without
    itself facing a nearby reachable surface.
    """
    from contour_clearance import visible as exposed
    from panel_exit import hits
    from unbend import dot

    pixels = exposed(g, body["x"][body["t"]])
    if pixels is None:
        return
    face = g["parent"][g["source"][g["active"]]]
    touched = np.bincount(face[pixels[:, 4].astype(int)], minlength=len(ref["t"]))
    t = ref["t"]
    tri = ref["x"][t]
    normal0 = vd.normals(stock)
    n = unit(normal(tri))
    clearance = vd.surface(np.vstack((ref["x"], tri.mean(1))), stock, normal0)[-1]
    depth = clearance[len(ref["x"]) :]
    close = (np.minimum(clearance[: len(ref["x"])][t].min(1), depth) < -5.0) & ref["active"]
    if not np.any(close & (touched > 0)):
        return
    eligible = (visible(ref, stock).sum(1) >= 3) & close
    hit = eligible & (touched > 0)
    if not hit.any():
        return
    reach, idx = hits(stock, tri[hit].mean(1), n[hit], 42.0)
    valid = (idx >= 0) & (dot(normal0[idx], n[hit]) > 0.35) & (reach > 2.0)
    confirmed = np.flatnonzero(hit)[valid]
    if not len(confirmed):
        return
    if method == "connected":
        from scipy.spatial import cKDTree

        points = ref["x"][np.unique(t[confirmed])]
        nearby = cKDTree(points).query(ref["x"])[0]
        eligible &= np.min(nearby[t], axis=1) < 40.0
    elif method == "direct":
        eligible &= hit
    elif method != "reachable":
        raise ValueError(method)
    support = np.zeros(len(q["x"]))
    support[t[eligible]] = 1.0
    return support
