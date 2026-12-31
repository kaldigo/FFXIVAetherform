import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from unbend import matrices
from unbend import length
from unbend import dot
from unbend import normal
import scoring


def source_triangles(z, r, h):
    # Use the chart of the parent cell. Large cells that cover a remeshed
    # seam cannot be safely extrapolated from just one parent.
    parent = z["parent"][z["source"][z["active"]]]
    ix = r["t"][parent]
    q = h["uv"][ix]
    e = q[:, 1:] - q[:, :1]
    uv = z["uv"][z["t"][z["active"]]]
    area = np.linalg.det(e)
    e = e.copy()
    e[abs(area) < 1.0e-12] = np.eye(2)
    w = (uv - q[:, :1]) @ np.linalg.inv(e)
    bar = np.concatenate((1 - w.sum(2, keepdims=True), w), 2)
    valid = (abs(area) > 1.0e-12) & (bar.min((1, 2)) > -0.025)
    return bar @ r["x"][ix], valid


def contacts(Q):
    hits = scoring.audit.c.contacts(Q, np.empty((0, 3, 3)))[1]
    i, j = hits[:, :2].astype(int).T
    good = np.minimum(scoring.audit.span(Q[i], Q[j]), scoring.audit.span(Q[j], Q[i])) > 0.10
    return i[good], j[good], hits[good, 2]


def axes(a, b):
    ar = np.roll(a, -1, 1) - a
    br = np.roll(b, -1, 1) - b
    y = np.concatenate(
        [
            normal(a)[:, None],
            normal(b)[:, None],
            np.cross(ar[:, :, None], br[:, None, :]).reshape(len(a), 9, 3),
        ],
        axis=1,
    )
    return y / length(y)[:, :, None].clip(1.0e-10)


def support(a, b, n):
    A = a @ n.transpose(0, 2, 1)
    B = b @ n.transpose(0, 2, 1)
    return B.min(1) - A.max(1), A.min(1) - B.max(1)


def rows(base, good, P, t, i, j):
    # The two face normals and the nine edge products are the complete set
    # of separating axes. Match their positive half spaces to the source.
    sel = good[i] & good[j]
    i = i[sel]
    j = j[sel]
    if not len(i):
        return None
    a, b = base[i], base[j]
    n = axes(a, b)
    l, r = support(a, b, n)
    valid = np.maximum(l, r) > 0.045
    A = P[t[i]]
    B = P[t[j]]
    current = axes(A, B)
    N = current * np.where(l > r, 1.0, -1.0)[:, :, None]
    gap = support(A, B, N)[0]
    valid &= (gap > -3.0) & ((n * current).sum(2) > 0.70)
    score = np.where(valid, gap + np.minimum(np.maximum(l, r), 0.35), -1.0e6)
    k = score.argmax(1)
    u = np.flatnonzero(valid.any(1))
    if not len(u):
        return None
    direction = N[u, k[u]]
    lower = np.clip(np.maximum(l, r)[u, k[u]] * 0.30, 0.035, 0.32)
    # Form the half spaces on both triangles, not just their centroids.
    v = t[i[u]].repeat(3, axis=1).ravel()
    w = np.tile(t[j[u]], (1, 3)).ravel()
    dirs = direction.repeat(9, axis=0)
    amount = lower.repeat(9) - dot(P[w] - P[v], dirs)
    keep = (amount > -0.6) & (v != w)
    return v[keep], w[keep], dirs[keep], amount[keep]


def excess(z, r):
    current = float(contacts(z["x"][z["t"][z["active"]]])[2].sum())
    info = dict(before=current, applied=False, excess=False)
    if current <= 0.1:
        return info
    source = float(contacts(r["x"][r["t"][r["active"]]])[2].sum())
    return dict(info, source=source, excess=current > source + 0.1)


def original_order(z, r, h, pin, b):
    """Recover only separation lost on the coarse sheet before remeshing."""
    info = excess(z, r)
    if not info["excess"]:
        return z, info
    trial, meta = separate(z, r, h, pin, b)
    if not meta or meta["history"][-1] >= info["before"] - 0.1:
        return z, info
    if (matrices(trial, r, pin)[6] & ~matrices(z, r, pin)[6]).any():
        return z, info
    return trial, dict(info, applied=True, **meta)


def separate(z, r, h, pin, b, trace=False):
    src, ok = source_triangles(z, r, h)
    F, x, tri, v, area, scale, bad, fixed, alias = matrices(z, r, pin)
    t = alias[z["t"][z["active"]]]
    P = x.copy()
    hist = []
    el = np.unique(np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    for it in range(5):
        i, j, hit = contacts(P[t])
        if not len(i):
            break
        temp = rows(src, ok, P, t, i, j)
        if temp is None:
            break
        a, c, d, amt = temp
        if trace:
            print(it, len(i), int(hit.sum()), len(amt), round(float(amt.max(initial=0)), 2), flush=True)
        if not len(amt):
            break
        mob = np.unique(np.r_[a, c])
        active = np.zeros(len(x), bool)
        active[mob] = True
        edge = el[active[el].any(1)]
        active[edge.ravel()] = True
        active[fixed] = False
        mob = np.flatnonzero(active)
        n = len(mob)
        if not n:
            break

        def mat(A, B, D):
            vals = np.column_stack([-D, D])
            ids = (np.c_[A, B][:, :, None] * 3 + np.arange(3)).reshape(-1, 6)
            return coo_matrix(
                (vals.ravel(), (np.arange(len(A)).repeat(6), ids.ravel())), shape=(len(A), 3 * len(x))
            ).tocsr()[:, active.repeat(3)]

        J = mat(a, c, d)
        edge = el[active[el].any(1)]
        N = mat(edge[:, 0].repeat(3), edge[:, 1].repeat(3), np.tile(np.eye(3), (len(edge), 1)))
        from scipy.sparse import eye

        H = eye(n * 3) + N.T @ N * 0.8
        rhs = H @ ((x - P)[mob].ravel())
        Y = np.zeros(n * 3)
        for gain in [10.0, 80.0, 140.0]:
            use = J @ Y < amt + 0.015
            R = J[use]
            Y = spsolve((H + gain * (R.T @ R)).tocsc(), rhs + gain * (R.T @ amt[use]))
        new = P.copy()
        new[mob] += Y.reshape(-1, 3)
        # Limit curvature change and prevent a positive cell becoming inverted.
        from scipy.sparse.csgraph import connected_components

        seen = np.diff(F[:, mob].indptr) > 0
        parents = tri[seen[tri].any(1)]
        G = F[parents.ravel()][:, mob]
        E = G[0::3] + G[1::3] + G[2::3]
        _, cc = connected_components(E.T @ E, directed=False)
        idx = seen[tri].any(1)
        lim = area[idx]
        for _ in range(6):
            test = dot(normal((F @ new)[parents]), v[idx])
            badtri = test < np.where(lim > 0, 0.35 * lim, lim - 0.0001 * scale[idx])
            blocks = np.union1d(cc[E[badtri].indices], cc[length(new[mob] - x[mob]) > 2.5])
            if not len(blocks):
                break
            ii = mob[np.isin(cc, blocks)]
            new[ii] = (P[ii] + new[ii]) * 0.5 if _ < 5 else P[ii]
        if length(new - P).max() < 0.001:
            break
        alt = contacts(new[t])[2].sum()
        if alt >= hit.sum():
            break
        P = new
        hist.append(round(float(alt), 3))
    if not hist:
        return z, {}
    return dict(z, x=z["x"] + (P - x)[alias]), dict(history=hist, peak=float(length(P - x).max()))
