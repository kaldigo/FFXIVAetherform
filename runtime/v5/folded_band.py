import numpy as np
from scipy.spatial import cKDTree
from unbend import normal
from unbend import unit
from unbend import dot
from unbend import length
from shell_fit import unique


def bands(ref, pin, reach=10.0):
    t = ref["t"]
    x = ref["x"]
    active = ref["active"]
    result = np.zeros(len(t), np.int8)
    if not len(pin):
        return result
    _, alias = unique(x.round(5))
    fixed = np.zeros(len(x), bool)
    fixed[alias[pin[pin < len(x)]]] = True
    corners = alias[t]
    sewn = fixed[corners].sum(1)
    src = x[t]
    centre = src.mean(1)
    live = np.flatnonzero(active)
    anchors = np.flatnonzero(active & (sewn > 0))
    if not len(anchors):
        return result
    pairs = cKDTree(centre[anchors]).sparse_distance_matrix(
        cKDTree(centre[live]), reach, output_type="coo_matrix"
    )
    a = anchors[pairs.row]
    b = live[pairs.col]
    n = unit(normal(src))
    i = dot(n[a], n[b]) < -0.8
    a = a[i]
    b = b[i]
    if not len(a):
        return result
    distances = length(src[a, :, None] - src[b, None, :])
    perm = distances.argmin(2)
    match = (np.diff(np.sort(perm, 1), axis=1) == 1).all(1)
    span = length(src - np.roll(src, 1, axis=1)).max(1)
    d = distances.min(2).max(1)
    match &= d < np.minimum(reach, 0.30 * np.minimum(span[a], span[b]) + 0.5)
    a = a[match]
    b = b[match]
    if not len(a):
        return result
    # The core has a sewn edge. One-sided UV duplicates and partial
    # returns can continue it but cannot create a band by themselves.
    core = sewn[a] >= 2
    if not core.any():
        return result
    main = np.r_[a[core], b[core]]
    at = np.zeros(len(x), bool)
    at[corners[main]] = True
    touches = at[corners].any(1)
    near = np.maximum(touches[a], touches[b])
    strip = np.r_[a[near], b[near]]
    at[corners[strip]] = True
    result[active & at[corners].any(1)] = 1
    result[strip] = 2
    result[main] = 3
    return result


def protection(surface, band, level, previous=None):
    parent = surface["parent"][surface["source"]]
    mask = (band[parent] >= level) & surface["active"]
    if previous is not None:
        mask |= previous
    return mask
