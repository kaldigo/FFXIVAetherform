import numpy as np
from shell_fit import vd
from scoring import audit


def bary(point, tri):
    p = point - tri[:, 0]
    a = tri[:, 1] - tri[:, 0]
    b = tri[:, 2] - tri[:, 0]
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
    ap, bp = dot(a, p), dot(b, p)
    denom = aa * bb - ab * ab
    ok = denom > 1.0e-9 * (aa * bb + 1.0e-25)
    denom = np.where(ok, denom, 1.0)
    u = (bb * ap - ab * bp) / denom
    v = (aa * bp - ab * ap) / denom
    v = np.stack((1.0 - u - v, u, v), axis=1)
    return v, ok


def addresses(z, h, pixels):
    faces = np.flatnonzero(z["active"])[pixels[:, 4].astype(int)]
    t = z["t"][faces]
    base = h["t"][z["parent"][z["source"][faces]]]
    at = np.column_stack((1.0 - pixels[:, 10:12].sum(1), pixels[:, 10:12]))
    locate = lambda coeff, x: np.einsum("ij,ijk->ik", coeff, x)
    uv, ok = bary(locate(at, z["uv"][t]), h["uv"][base])
    ok &= uv.min(1) > -0.005
    # Collapsed UV strips need a geometric address. Bound extrapolation
    # both in model space and in the coordinates of the source triangle.
    missed = np.flatnonzero(~ok)
    if len(missed):
        target = locate(at[missed], z["x"][t[missed]])
        X = audit.integrity.sample(z, "x")[: len(h["x"])]
        tri = X[base[missed]]
        weights, valid = bary(target, tri)
        valid &= (weights.min(1) > -0.05) & (np.linalg.norm(locate(weights, tri) - target, axis=1) < 4.0)
        uv[missed] = np.where(valid[:, None], weights, 1.0 / 3.0)
        ok[missed] = valid
    uv = uv.clip(0.0, 1.0)
    uv /= uv.sum(1, keepdims=True)
    return locate(uv, h["x"][base]), ok


def risk(z, h, pix, stock):
    if not len(pix):
        return np.zeros(0, bool), {}
    # One address per parent sub-cell and retain all pixels in its group.
    # Deterministic even when the visibility buffers enumerate views in a
    # different order. Do not multiply the reference queries for 16 cameras.
    key = np.column_stack((pix[:, 4], np.rint(pix[:, 10:12] * 8.0)))
    _, i, unique = np.unique(key, axis=0, return_index=True, return_inverse=True)
    points, ok = addresses(z, h, pix[i])
    gap = vd.surface(points, stock, vd.normals(stock))[-1]
    idx = unique.ravel()
    live = ok[idx] & (gap[idx] >= -1.0)
    return live, dict(
        known=float(ok[idx].mean()),
        shallow=float(live.mean()),
        depth=float(np.median(gap[idx])),
        cells=len(i),
    )
