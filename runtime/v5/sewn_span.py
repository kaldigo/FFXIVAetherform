import numpy as np
from scipy.spatial import cKDTree
from shell_fit import unique
from folded_band import bands


def continuous(ref, pin, *, join=0.0, minimum=3):
    tags = bands(ref, pin)
    if not np.any(tags):
        return tags
    x = ref["x"]
    t = ref["t"]
    active = ref["active"]
    _, alias = unique(x.round(5))
    corners = alias[t[tags == 3]]
    edges = corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    locked = np.isin(edges, alias[pin[pin < len(x)]]).all(1)
    edges = np.unique(np.sort(edges[locked], axis=1), axis=0)
    # A pair of shoulders touching at one centre point carries no
    # information about how a bend continues through a curved band.
    degree = np.bincount(edges.ravel(), minlength=int(alias.max()) + 1)
    sustained = (degree[edges] > 1).any(1)
    if sustained.sum() < minimum:
        return np.zeros_like(tags)
    if not join:
        return tags
    # A nearby lacing or loop can span several short cells of the band.
    # Mark its incident edges for the same flexion test. This never pins
    # an accessory, projects it to the skin or extends inlay protection.
    near = np.unique(t[tags > 0])
    test = np.setdiff1d(np.unique(t[active & (tags == 0)]), near)
    if not len(test):
        return tags
    dist = cKDTree(x[near]).query(x[test], distance_upper_bound=join)[0]
    connected = np.zeros(len(x), bool)
    connected[test[dist < join]] = True
    # Expand inside each UV island by one neighbor to include its return.
    touch = active & connected[t].any(1)
    connected[t[touch]] = True
    tags[(tags == 0) & active & connected[t].any(1)] = 1
    return tags
