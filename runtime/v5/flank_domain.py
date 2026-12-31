from scipy.spatial import cKDTree
import numpy as np
from unbend import length
from unbend import normal
from free_response import ramp
from shell_fit import vd


def clearance(x, t, weight, peak, b):
    active = t[np.max(abs(weight[t]), axis=1) * peak > 0.05]
    if not len(active):
        return
    ids = np.unique(active)
    edges = np.unique(np.sort(active[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    edges = edges[length(x[edges[:, 0]] - x[edges[:, 1]]) > 20.0]
    faces = active[length(normal(x[active])) > 600.0]
    groups = (ids[:, None], edges, faces)
    position = np.vstack([x[a].mean(1) for a in groups])
    scale = np.concatenate([weight[a].mean(1) for a in groups])
    body = b["x"][b["t"]]
    _, _, _, _, directions, gap = vd.surface(position, body, vd.normals(body))
    rate = scale * directions[:, 0]
    mx = np.full(len(position), peak)
    support = (rate > 0.03) & (abs(scale) > 0.08)
    mx[support] = np.maximum(0.0, gap[support] - 1.5) / (rate[support] + 0.04)
    return groups, mx


def freedom(x, locked, groups, limits, weight, goal, reach):
    high = 0.65 * goal
    pinned = np.zeros(len(x), bool)
    pinned[locked] = True
    # If an edge or surface sample has insufficient space, keep all its
    # corners stationary. The fitted sector away from that contact can move.
    start = 0
    for g in groups:
        touch = limits[start : start + len(g)] < high
        pinned[g[touch]] = True
        start += len(g)
    if not pinned.any():
        return weight
    if not np.any((abs(weight) * high > 0.05) & ~pinned):
        return
    # Mirror the restriction, never the actual mesh. A seam on either side
    # sets the same maximum allowance at both flanks of a fitted panel.
    loc = x.copy()
    loc[:, 0] = abs(loc[:, 0])
    distance = cKDTree(loc[pinned]).query(loc, distance_upper_bound=reach + 6.0)[0]
    value = weight * ramp((distance - 6.0) / reach)
    if abs(value).max(initial=0.0) * high > 0.55:
        return value


def plan(x, t, b, weight, goal, locked, reach=130.0):
    blocked = abs(weight[locked]).max(initial=0.0) * goal > 0.01
    weight = weight.copy()
    weight[locked] = 0.0
    result = clearance(x, t, weight, goal, b)
    if result is None:
        return
    groups, limits = result
    safe = min(goal, limits.min(initial=goal))
    if safe >= 1.0 and not blocked:
        return safe, weight
    allowed = freedom(x, locked, groups, limits, weight, goal, reach)
    if allowed is not None:
        return goal, allowed
