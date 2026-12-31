import numpy as np
from unbend import length
from unbend import dot
from free_response import ramp
from elbow_domain import unit
from elbow_domain import exposure


def inward(arm, normal, axis):
    # The swept radial vector has the components u*cos(t)+v*sin(t).
    # Over one quadrant the worst loss is at one of the ends or at
    # the stationary point where the projected radial vector is negative.
    side = np.cross(axis, arm)
    u = dot(np.cross(side, axis), normal)
    v = dot(side, normal)
    return np.maximum(0.0, np.where((u < 0.0) & (v < 0.0), u + np.hypot(u, v), u - v))


def limit(q, palette, side, ids, requested, ordinary, current, space, *, ratio=0.60):
    allowed = np.minimum(ordinary, requested)
    candidate = 0.85 * requested
    active = np.flatnonzero(candidate > allowed + 0.0001)
    if not len(active):
        return allowed
    rig = dict(zip(palette, q["pivots"]))
    openness = exposure(q["x"], q["t"], rig, side)
    free = ramp(np.asarray((openness - 0.24) / 0.53))
    if free <= 0.001:
        return allowed
    a, b, c = [rig[k + "_" + side] for k in ("j_ude_a", "j_ude_b", "j_te")]
    base = unit(b - a)
    axis = unit(np.cross(base, c - b))
    idx = ids[active]
    r = q["x"][idx] - b
    front = r @ np.cross(axis, base)
    lever = inward(r, q["normal"][idx], axis)
    # A nearly tangent vertex can still drag its shorter neighbour.
    # Keep a fraction of the actual radius and an edge allowance.
    cost = np.maximum(lever, 0.52 * length(r)).clip(8.0)
    cap = (ratio * space[idx] / cost - current[active]).clip(0.0)
    increase = (np.minimum(cap, candidate[active]) - allowed[active]).clip(0.0)
    allowed[active] += increase * free * ramp((front - 2.0) / 30.0)
    return allowed
