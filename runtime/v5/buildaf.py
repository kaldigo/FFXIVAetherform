from scipy.spatial import cKDTree
from shape_audit521 import norm
from build import unit
from build import normal
import numpy as np


def dot(a, b):
    return (a * b).sum(-1)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def tri2(z):
    return cross(z[:, 1] - z[:, 0], z[:, 2] - z[:, 0])


def addr(points, tri):
    # exact containing face first, barycentric fallback at the chart boundary
    a, b, c0 = tri.transpose(1, 0, 2)
    e = b - a
    f = c0 - a
    D = cross(e, f)
    k = []
    bc = []
    for px in np.array_split(points, 1 + len(points) // 200):
        rel = px[:, None] - a
        u = cross(rel, f) / D
        v = cross(e, rel) / D
        bary = np.stack([1 - u - v, u, v], 2)
        face = bary.min(2).argmax(1)
        k.extend(face)
        bc.extend(bary[np.arange(len(px)), face])
    return np.array(k), np.array(bc)


def boundary(t):
    e = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, count = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    return edges[count == 1]


def afmesh(b, lo, hi):
    x = b["x"]
    t = b["t"]
    sub = t[((x[t, 1] > lo - 40) & (x[t, 1] < hi + 40)).all(1)]
    _, first, inv = np.unique(x.round(3), axis=0, return_index=True, return_inverse=True)
    t = inv.ravel()[sub]
    t = t[np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]]
    idx, t = np.unique(t, return_inverse=True)
    t = t.reshape(-1, 3)
    x = x[first[idx]]
    n = np.zeros_like(x)
    np.add.at(n, t, normal(x[t])[:, None])
    return x, t, unit(n), first[idx]


def project(x, n, A):
    tree = cKDTree(x)
    mid = A.mean(1)
    ns = unit(normal(A))
    candidates = tree.query_ball_point(mid, norm(A - mid[:, None]).max(1) + 10)
    rows = np.repeat(np.arange(len(A)), [len(z) for z in candidates])
    ids = np.concatenate(candidates).astype(int)
    a, b, c0 = A[rows].transpose(1, 0, 2)
    e = b - a
    f = c0 - a
    g = x[ids] - a
    d = n[ids]
    den = dot(d, ns[rows])
    off = -dot(g, ns[rows]) / np.where(abs(den) > 0.01, den, 1)
    rel = g + d * off[:, None]
    nn = normal(A)[rows]
    nn /= np.maximum(dot(nn, nn)[:, None], 1e-12)
    u = dot(np.cross(rel, f), nn)
    v = dot(np.cross(e, rel), nn)
    bc = np.stack([1 - u - v, u, v], 1)
    keep = (bc.min(1) > -1e-6) & (abs(den) > 0.52) & (off >= -8) & (off < 6)
    sel = np.where(keep)[0]
    sel = sel[np.argsort(abs(off[sel] - 1))]
    sel = sel[np.unique(ids[sel], return_index=True)[1]]
    return ids[sel], rows[sel], bc[sel], off[sel]
