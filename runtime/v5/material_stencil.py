import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse import vstack
from unbend import dot
from unbend import length


def near(p, q, k=24):
    if not len(q):
        return np.array([], int), np.array([], int)
    dist, idx = cKDTree(q).query(p, k=k, distance_upper_bound=38.0)
    i, j = np.where(dist < 38.0)
    return i, idx[i, j]


def rows(index, weights, points, radius, fixed=None):
    n = len(points)
    delta = np.einsum("ij,ijk->ik", weights, points[index])
    d = length(delta)
    keep = d < radius
    if fixed is not None:
        # Extend the reach only across an imposed displacement at an
        # attachment. Avoid coupling other pleats or neighbouring panels.
        pinned = fixed[index]
        keep &= (d < 8.0) | ((pinned * abs(weights)).sum(1) > 0.05)
    index = index[keep]
    weights = weights[keep]
    d = d[keep]
    # A link across a 1mm seam carries much more information than
    # approaching another piece of material 8mm away.
    weights = weights / (0.65 + d[:, None])
    return coo_matrix(
        (weights.ravel(), (np.arange(len(index)).repeat(4), index.ravel())), shape=(len(index), n)
    ).tocsr()


def stencil(x, t, radius=8.0, fixed=None, *, protect=False, features=False):
    # A closest feature on two triangles is either a point facing a cell,
    # or an interior point on each of two non-incident edges.
    original = t
    t = np.unique(np.sort(t, axis=1), axis=0)
    p = x[t]
    ids = np.unique(t)
    i, j = near(x[ids], p.mean(1))
    i = ids[i]
    mask = (i[:, None] != t[j]).all(1)
    i = i[mask]
    j = j[mask]
    a, b, c = p[j].transpose(1, 0, 2)
    u = b - a
    v = c - a
    s = x[i] - a
    uu = dot(u, u)
    uv = dot(u, v)
    vv = dot(v, v)
    su = dot(s, u)
    sv = dot(s, v)
    det = uu * vv - uv**2
    h = (su * vv - sv * uv) / det.clip(0.00001)
    k = (sv * uu - su * uv) / det.clip(0.00001)
    ok = (det > 0.00001) & (h >= -0.001) & (k >= -0.001) & (h + k <= 1.001)
    V = rows(np.c_[i, t[j]][ok], np.c_[np.ones(len(i)), h + k - 1.0, -h, -k][ok], x, radius, fixed)
    if protect:
        shield = np.zeros(len(x), bool)
        shield[V.indices] = True
    edge = np.unique(t[:, [0, 1, 0, 2, 1, 2]].reshape(-1, 2), axis=0)
    mid = x[edge].mean(1)
    i, j = near(mid, mid, 18)
    keep = (i < j) & ~np.any(edge[i, :, None] == edge[j, None, :], axis=(1, 2))
    addr = np.c_[edge[i[keep]], edge[j[keep]]]
    a, b, c, d = x[addr].transpose(1, 0, 2)
    u = b - a
    v = d - c
    r = c - a
    uu = dot(u, u)
    uv = dot(u, v)
    vv = dot(v, v)
    ru = dot(r, u)
    rv = dot(r, v)
    det = uu * vv - uv * uv
    h = (ru * vv - rv * uv) / det.clip(0.00001)
    k = (ru * uv - rv * uu) / det.clip(0.00001)
    ok = (det > 0.001) & (h > 0) & (h < 1) & (k > 0) & (k < 1)
    E = rows(addr[ok], np.c_[1.0 - h, h, k - 1.0, -k][ok], x, radius, fixed)
    if protect:
        shield[E.indices] = True
        return shield[original].any(1)
    S = vstack([V, E], format="csr")
    if features:
        return S
    return S.T @ S
