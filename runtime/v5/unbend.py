from scipy.sparse import coo_matrix
from scipy.sparse import vstack
from scipy.sparse import eye
from scipy.optimize import minimize
import scoring
from orientation import dot
from orientation import normal
import numpy as np
from orientation import length
from orientation import unit


def matrices(z, r, pin):
    # Race conversion rotates the reference slightly. Match the audit exactly.
    from race import pbd

    if all(k in pbd for k in r["names"]):
        ref = scoring.racepos(r["x"], r["w"], r["names"])
    else:
        ref = r["x"]
    _, first, alias = np.unique(z["x"].round(6), axis=0, return_index=True, return_inverse=True)
    alias = alias.ravel()
    x = z["x"][first]
    t = z["t"]
    n = len(x)
    fixed = np.zeros(n, bool)
    fixed[alias[z["sample"][pin][z["sw"][pin] > 1.0e-8]]] = True
    coords = alias[z["sample"][: len(ref)]]
    sw = z["sw"][: len(ref)]
    M = coo_matrix((sw.ravel(), (np.arange(len(ref)).repeat(3), coords.ravel())), shape=(len(ref), n)).tocsr()
    M.eliminate_zeros()
    F = vstack([eye(n), M], format="csr")
    tri = np.vstack([alias[t], r["t"] + n])
    base = normal(ref[r["t"]])
    j = z["parent"][z["source"]]
    v = unit(np.vstack([base[j], base]))
    p = (F @ x)[tri]
    a = dot(v, normal(p))
    scale = length(p - np.roll(p, -1, axis=1)).max(1).clip(0.01)
    # Do not amplify near-degenerate native padding or touch hidden faces
    # except for preserving their current winding.
    mass = np.r_[length(normal(p[: len(t)])), length(base)]
    valid = np.r_[z["active"] & (length(base[j]) > 0.01), r["active"]] & (mass > 0.01)
    bad = valid & (a < 0)
    return F, x, tri, v, a, scale, bad, fixed, alias


def correct(z, r, pin, expand=False):
    F, x, tri, v, area, scale, bad, fixed, alias = matrices(z, r, pin)
    if not np.any(bad):
        return z, {}
    size = len(z["t"])
    # Lock untouched regions and apply the constraints on every incident triangle.
    mobile = np.unique(F[tri[bad].ravel()].indices)
    mobile = mobile[~fixed[mobile]]
    if expand and len(mobile):
        # An inverted sliver can be wedged between two short, healthy cells.
        # Include its adjacent ring rather than collapsing it against the edge.
        touched = np.diff(F[:, mobile].indptr) > 0
        extra = np.unique(F[tri[touched[tri].any(1)].ravel()].indices)
        mobile = extra[~fixed[extra]]
    if not len(mobile):
        return z, {}
    local = F[:, mobile]
    seen = np.diff(local.indptr) > 0
    sel = np.flatnonzero(seen[tri].any(1))
    q = tri[sel]
    p = (F @ x)[q]
    base = area[sel]
    maxLen = scale[sel]
    dir0 = v[sel]
    # A healthy triangle should keep at least a quarter of its projected area.
    # Express deficits as distances, so submillimetre cells do not dominate.
    goal = base * 0.25
    problem = bad[sel]
    goal[base <= 0] = base[base <= 0]
    goal[problem] = np.minimum(0.08 * length(normal(p[problem])), 0.05 * maxLen[problem])
    coeff = np.where(sel >= size, 4.0, 1.0)
    target = goal / maxLen
    normals = dir0 / maxLen[:, None]
    L = local[q.ravel()].tocsr()
    LT = L.transpose().tocsr()

    def cost(x0, alpha):
        d = x0.reshape(-1, 3)
        y = p + (L @ d).reshape(-1, 3, 3)
        deficit = np.minimum(0, dot(normals, normal(y)) - target)
        wt = alpha * coeff * deficit
        # d normal(a,b,c).n / da = (b-c) x n
        grad = np.cross(y[:, [1, 2, 0]] - y[:, [2, 0, 1]], (wt[:, None] * normals)[:, None])
        # Let the neighbourhood share the correction before applying the
        # hard five-millimetre displacement check.
        excess = np.maximum(length(d) - 4.9, 0.)
        energy = x0 @ x0 + wt @ deficit + alpha * (excess @ excess)
        grad0 = x0 + alpha * (excess[:, None] * unit(d)).ravel()
        return 0.5 * energy, grad0 + (LT @ grad.reshape(-1, 3)).ravel()

    x0 = np.zeros(3 * len(mobile))
    for a in [80.0, 2000.0, 100000.0] if expand else [80.0, 4000.0]:
        x0 = minimize(
            cost, x0, args=(a,), method="L-BFGS-B", jac=True, options=dict(maxiter=60, maxcor=6, ftol=1.0e-10)
        ).x
    delta = np.zeros_like(x)
    delta[mobile] = x0.reshape(-1, 3)
    # Independently reject any connected corrections which would reverse
    # other cells or displace a point more than a local modelling change.
    from scipy.sparse.csgraph import connected_components

    E = L[0::3] + L[1::3] + L[2::3]
    _, comp = connected_components(E.T @ E, directed=False)
    badcomp = np.unique(comp[length(delta[mobile]) > 5])
    delta[mobile[np.isin(comp, badcomp)]] = 0
    nx = p + (L @ delta[mobile]).reshape(-1, 3, 3)
    after = dot(dir0, normal(nx))
    fail = ((base > 0) & (after < 0.08 * base)) | ((base < 0) & (after < base - 0.01 * maxLen))
    if fail.any():
        discard = comp[np.unique(E[fail].indices)]
        if expand:
            # A single threatened triangle should not undo a whole panel. Back
            # off the connected step until all positive areas are preserved.
            for _ in range(7):
                delta[mobile[np.isin(comp, discard)]] *= 0.5
                test = p + (L @ delta[mobile]).reshape(-1, 3, 3)
                trial = dot(dir0, normal(test))
                fail = ((base > 0) & (trial < 0.08 * base)) | ((base < 0) & (trial < base - 0.01 * maxLen))
                if not fail.any():
                    break
                discard = comp[np.unique(E[fail].indices)]
            if fail.any():
                delta[mobile[np.isin(comp, discard)]] = 0
        else:
            delta[mobile[np.isin(comp, discard)]] = 0
    final = p + (L @ delta[mobile]).reshape(-1, 3, 3)
    after = dot(dir0, normal(final))
    assert not np.any((after < 0) & (base > 0))
    residue = (after < 0) & problem
    ret = dict(z, x=z["x"] + delta[alias])
    meta = dict(
        start=int(bad[:size].sum()),
        end=int(np.sum(residue & (sel < size))),
        flags=int(bad[size:].sum()),
        remain=int(np.sum(residue & (sel >= size))),
        maxCorrection=float(length(delta).max()),
    )
    return ret, meta
