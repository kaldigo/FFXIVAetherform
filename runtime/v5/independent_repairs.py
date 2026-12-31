import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import scoring
from unbend import matrices
from unbend import length
from edge_lock import common
from matched import pairs
from race import pbd


def material_pairs(r):
    x = scoring.racepos(r["x"], r["w"], r["names"]) if all(k in pbd for k in r["names"]) else r["x"]
    return np.hstack([common(r), pairs(x, r["w"], r["t"][r["active"]])])


def conflicts(z, q, r, pin, b):
    # Use changed face IDs to locate local increases in exposed contact.
    x = z["x"]
    t = z["t"][z["active"]]
    body = b["x"][b["t"]]
    n = len(t)

    def hits(Q):
        A = Q[t]
        H = scoring.audit.c.contacts(A, body)[1]
        i, j = H[:, :2].astype(int).T
        other = np.vstack([A, body])[j]
        deep = np.minimum(scoring.audit.span(A[i], other), scoring.audit.span(other, A[i])) > 0.1
        return dict(
            zip((i[deep].astype("int64") * (len(t) + len(body)) + j[deep]).tolist(), H[deep, 2].tolist())
        )

    before = hits(x)
    after = hits(q["x"])
    reject = set()
    for k, v in after.items():
        if v <= before.get(k, 0) + 1.0e-5:
            continue
        a, c = divmod(k, n + len(body))
        reject.add(a)
        if c < n:
            reject.add(c)
    return np.unique(t[sorted(reject)]) if reject else np.empty(0, int)


def retain(z, q, r, pin, b):
    x = z["x"]
    t = z["t"]
    dx = q["x"] - x
    if not np.any(dx):
        return z
    # A source corner may depend on three cut vertices. Never roll back only
    # part of one changed material neighbourhood.
    changed = length(dx) > 0
    link = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    ng, idx = np.unique(x.round(6), axis=0, return_inverse=True)
    idx = idx.ravel()
    edges = idx[link[changed[link].all(1)]]
    _, cluster = connected_components(
        coo_matrix((np.ones(len(edges)), edges.T), shape=(len(ng), len(ng))), directed=False
    )
    comp = cluster[idx]
    bad = conflicts(z, q, r, pin, b)
    a, c = material_pairs(r)

    def sep(o):
        p = scoring.audit.integrity.sample(o, "x")
        return length(p[a] - p[c])

    split = sep(q) > sep(z) + 1.0e-6
    if split.any():
        bad = np.union1d(bad, z["sample"][np.r_[a[split], c[split]]].ravel())
    dx[np.isin(comp, comp[bad])] = 0
    if not np.any(dx):
        return z
    result = dict(z, x=x + dx)
    if np.any(sep(result) > sep(z) + 1.0e-6):
        return z
    if (matrices(result, r, pin)[6] & ~matrices(z, r, pin)[6]).any():
        return z
    return result
