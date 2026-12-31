import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from unbend import length
from unbend import dot
from unbend import normal
from unbend import unit
from free_response import pack

PERM = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]])


def pairs(q, width=6.0):
    x = q["x"]
    t = np.unique(np.sort(q["t"], axis=1), axis=0)
    A = x[t]
    area = length(normal(A))
    span = length(A - np.roll(A, 1, axis=1)).max(1)
    good = (area > 0.3) & (span > 1.0)
    A, t, span = A[good], t[good], span[good]
    centre = A.mean(1)
    n = unit(normal(A))
    tree = cKDTree(centre)
    # Limit proposals in high resolution zones. At least one entire
    # triangle must align. A pair of nearby points alone is insufficient.
    if not len(A):
        return np.empty((0, 2), int)
    d, v = tree.query(centre, k=9, distance_upper_bound=width)
    i, k = np.where(np.isfinite(d))
    j = v[i, k]
    active = (i != j) & (abs(dot(n[i], n[j])) > 0.91)
    ij = np.unique(np.sort(np.c_[i[active], j[active]], axis=1), axis=0)
    out = []
    for first in range(0, len(ij), 8192):
        i, j = ij[first : first + 8192].T
        a, b = A[i], A[j]
        cost = length(b[:, PERM] - a[:, None]).max(2)
        choice = cost.argmin(1)
        order = PERM[choice]
        offsets = b[np.arange(len(b))[:, None], order] - a
        g = np.sum(offsets * n[i, None, :], axis=2)
        error = length(offsets - g[:, :, None] * n[i, None, :])
        scale = np.minimum(span[i], span[j])
        take = cost.min(1) <= np.minimum(width, 0.23 * scale + 0.25)
        take &= (np.min(g, axis=1) > -0.06) | (np.max(g, axis=1) < 0.06)
        take &= (error <= np.maximum(0.22, 1.45 * abs(g))).all(1)
        u = t[i[take]]
        v = t[j[take, None], order[take]]
        out.append(np.c_[u.ravel(), v.ravel()])
    if not out:
        return np.empty((0, 2), int)
    p = np.vstack(out)
    return np.unique(np.sort(p[p[:, 0] != p[:, 1]], axis=1), axis=0)


def quantize(z, q, links, tolerance=0.08):
    if not len(links):
        return z
    head = q["head"]
    w = z["w"][head].astype(float) / 255.0
    i, j = links.T
    keep = (abs(w[i] - w[j]).sum(1) <= 2 * tolerance) & (q["free"][i] | q["free"][j])
    i, j = i[keep], j[keep]
    if not len(i):
        return z
    linked = np.unique(np.r_[i, j])
    g = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(w),) * 2)
    _, label = connected_components(g, directed=False)
    # No transitive chains spanning a thin pleat or reaching another limb.
    _, key, mass = np.unique(label[linked], return_inverse=True, return_counts=True)
    n = len(mass)

    def span(a):
        hi = np.full((n, a.shape[1]), -np.inf)
        lo = -hi
        np.maximum.at(hi, key, a)
        np.minimum.at(lo, key, a)
        return hi - lo

    valid = (mass <= 12) & (length(span(q["x"][linked])) < 8.0)
    valid &= span(w[linked]).sum(1) <= 2.0 * tolerance
    valid &= np.bincount(key, weights=~q["free"][linked]) == 0
    if not valid.any():
        return z
    # Only the synthesized response is read here. Quantize exactly once
    # for each stack so a one-unit difference cannot open the layer.
    total = np.zeros((n, w.shape[1]))
    np.add.at(total, key, w[linked])
    old = z["w"][head].copy()
    take = valid[key]
    old[linked[take]] = pack(total[valid] / mass[valid, None])[np.cumsum(valid)[key[take]] - 1]
    return dict(z, w=old[q["alias"]])
