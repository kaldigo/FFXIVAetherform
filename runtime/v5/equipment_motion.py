import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from shell_fit import unique
from unbend import length
from fit import pack
from race import pbd


def regions(ref):
    # Classify unsupported, fringe, soft, moving and dominant zones.
    # No exact source weight samples cross the analysis boundary.
    cols = [j for j, k in enumerate(ref["names"]) if k not in pbd and np.any(ref["w"][:, j] > 0.0)]
    if not cols:
        return [], None
    return [str(ref["names"][j]) for j in cols], np.digitize(
        ref["w"][:, cols], [0.001, 0.09, 0.27, 0.54, 0.85]
    )


def split_support(w, base, names, parents, field):
    # Reallocate integer bytes from the actual host only. With the
    # equipment at local bind every resulting transform stays identical.
    count = len(base)
    out = np.pad(w, ((0, 0), (0, len(names))))
    for host in sorted(set(parents[k] for k in names)):
        h = base.index(host)
        ids = np.array([j for j, k in enumerate(names) if parents[k] == host])
        for i in np.flatnonzero((w[:, h] > 0) & (field[:, ids].sum(1) > 0.0)):
            budget = int(w[i, h])
            requested = field[i, ids] * 255.0
            scaled = requested * min(1.0, budget / requested.sum())
            allocated = np.floor(scaled).astype(int)
            extra = round(scaled.sum()) - allocated.sum()
            allocated[np.argsort(allocated - scaled, kind="stable")[:extra]] += 1
            # Avoid repacking or dropping unrelated generated influences.
            spare = 8 - np.count_nonzero(out[i])
            if np.count_nonzero(allocated) > spare + int(allocated.sum() == budget):
                allocated[np.argsort(-allocated, kind="stable")[spare:]] = 0
            out[i, h] -= int(allocated.sum())
            out[i, count + ids] = allocated
    assert np.all(out.sum(1) == 255) and np.all((out > 0).sum(1) <= 8)
    return out


def generate(z, pin, names, classes, parents=None):
    if not names:
        return z, {}
    if any(k in z["names"] for k in names):
        raise ValueError("Duplicate equipment channels")
    verts, rev = unique(np.c_[z["x"].round(6), z["w"]])
    x = z["x"][verts]
    count = len(classes)
    samples = rev[z["sample"][:count]]
    bary = z["sw"][:count]
    C = coo_matrix(
        (bary.ravel(), (np.arange(count).repeat(samples.shape[1]), samples.ravel())), shape=(count, len(x))
    ).tocsr()
    C.eliminate_zeros()
    anchors = np.zeros(len(x), bool)
    anchors[C[pin].indices] = True
    # The material graph follows triangles. Do not bind an adjacent but
    # unrelated component to the same equipment bone by distance alone.
    t = rev[z["t"]]
    ab = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    a, b = ab[unique(ab)[0]].T
    size = length(x[a] - x[b])
    g = 1.0 / (size * size + 1.0)
    G = coo_matrix(
        (np.r_[g, g, -g, -g], (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(len(x), len(x))
    ).tocsc()
    target = np.array([0.0, 0.045, 0.18, 0.4, 0.7, 0.96])[classes]
    target /= target.sum(1, keepdims=True).clip(1.0)
    # Area near an anchor is part of the skin seam, even if a little
    # secondary influence was painted over the seam in the native mesh.
    target[pin] = 0.0
    movable = np.flatnonzero(~anchors)
    H = C.T @ C + 28.0 * G + diags(np.full(len(x), 0.0004))
    A = H.tocsc()[movable][:, movable]
    residual = np.zeros((len(x), len(names)))
    residual[movable] = splu(A).solve((C.T @ target)[movable]).clip(0.0, 1.0)
    residual[residual < 0.009] = 0.0
    residual /= residual.sum(1, keepdims=True).clip(1.0)
    W = np.column_stack([z["w"][verts] / 255.0 * (1.0 - residual.sum(1, keepdims=True)), residual])
    w = (
        pack(W)
        if parents is None
        else split_support(z["w"][verts], list(z["names"]), names, parents, residual)
    )
    assert np.array_equal(w[anchors, : -len(names)], z["w"][verts[anchors]])
    assert not w[anchors, -len(names) :].any()
    active = np.unique(t[z["active"]])
    used = {k: int(np.count_nonzero(w[active, j - len(names)])) for j, k in enumerate(names)}
    return dict(z, w=w[rev], names=np.array(list(z["names"]) + names)), dict(equipmentVertices=used)
