import numpy as np
from unbend import length
from joint_envelope import targets as proposal


def bounded(z, q, mode="hinge", *, budget=0.55, neighbours=True, swept=False):
    change = proposal(z, q, mode)
    if not np.any(change):
        return change
    x = q["x"]
    t = q["t"]
    # An edge midpoint has to travel with both corners of that edge.
    # Allow a shorter edge to draw more strongly on either corner's room.
    margin = (q["gap"] - 1.0).clip(0.0)
    if swept:
        from hinge_radius import limit

        space = margin.copy()
    if neighbours:
        local = margin.copy()
        for k in range(3):
            a, b = t[:, k], t[:, (k + 1) % 3]
            # Do not propagate a crease through the entire sheet.
            distance = length(x[a] - x[b])
            cost = distance * 0.17
            np.minimum.at(local, a, margin[b] + cost)
            np.minimum.at(local, b, margin[a] + cost)
            if swept:
                toll = distance * 0.25
                np.minimum.at(space, a, margin[b] + toll)
                np.minimum.at(space, b, margin[a] + toll)
        margin = local
    palette = list(z["names"])
    for side in ("l", "r"):
        joint = "n_hhiji_" + side
        if joint not in palette:
            continue
        j = palette.index(joint)
        ids = np.flatnonzero(change[:, j] > 1.0e-9)
        if not len(ids):
            continue
        f = palette.index("j_ude_b_" + side)
        r = x[ids] - q["pivots"][j]
        radius = length(r)
        # The most inward projection of a rotated radius is -|r|.
        # Relative to the initial tangent plane, at most |r|+r.n is lost.
        n = q["normal"][ids]
        distance = (radius + np.einsum("ij,ij->i", n, r)).clip(2.0)
        # Charge already generated motion before adding more. A deficit
        # in the forearm channel is not itself clearance for the helper.
        weight = q["w"][ids]
        skin = q["goal"][ids]
        current = (weight[:, j] - skin[:, j]).clip(0.0) + (weight[:, f] - skin[:, f]).clip(0.0)
        keep = (budget * margin[ids] / distance - current).clip(0.0)
        if swept:
            keep = limit(q, palette, side, ids, change[ids, j], keep, current, space)
        change[ids] *= np.minimum(1.0, keep / change[ids, j])[:, None]
    return change
