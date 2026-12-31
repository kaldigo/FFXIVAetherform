import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from unbend import length
from unbend import unit
from unbend import dot
from unbend import normal


def components(x, t):
    p, q = cKDTree(x).query_pairs(0.01, output_type="ndarray").T
    i, j = t[:, [0, 1, 2]].ravel(), t[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(i) + len(p)), (np.r_[i, p], np.r_[j, q])), shape=(len(x),) * 2)
    return connected_components(graph, directed=False)[1]


def cells(h, active, radius=5.0):
    x, t = h["x"], h["t"]
    comp = components(x, t[active])
    label = comp[t[:, 0]]
    ids = np.flatnonzero(active)
    pairs = cKDTree(x[t[ids]].mean(1)).query_pairs(radius, output_type="ndarray")
    i, j = ids[pairs.T]
    keep = label[i] != label[j]
    i, j = i[keep], j[keep]
    a, b = x[t[i]], x[t[j]]
    n, u = unit(normal(a)), unit(normal(b))
    side = dot(n, u)
    # Resolve both windings. Each matched corner must project onto the
    # same side of the support and have similar tangential position.
    perm = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]])
    cost = length(b[:, perm] - a[:, None]).max(2)
    k = cost.argmin(1)
    order = perm[k]
    shift = b[np.arange(len(b))[:, None], order] - a
    gap = np.sum(shift * n[:, None], axis=2)
    offset = length(shift - gap[:, :, None] * n[:, None])
    span = length(a - np.roll(a, 1, axis=1)).max(1)
    aligned = (abs(side) > 0.94) & (cost.min(1) < np.minimum(radius, 0.25 * span + 0.5))
    aligned &= (np.min(gap, axis=1) > 0.05) | (np.max(gap, axis=1) < -0.05)
    aligned &= offset.max(1) < np.maximum(0.65, np.abs(gap).mean(1) * 1.5)
    # Retain competing candidates for the assembly check. A stack may
    # include several corresponding faces at different offsets.
    return comp, label, i[aligned], j[aligned], order[aligned], side[aligned], gap[aligned]


def groups(raw, ref):
    comp, layer, i, j, match, side, gap = cells(raw, ref["active"])
    both = {}
    for a, b, k, sign, g in zip(i, j, match, side, gap):
        if layer[a] > layer[b]:
            a, b = b, a
            k = np.argsort(k)
        both.setdefault((int(layer[a]), int(layer[b]), int(np.sign(sign))), []).append((int(a), int(b), k))
    return comp, layer, both
