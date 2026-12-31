import numpy as np
from free_response import ramp
from unbend import length


def targets(z, q, mode):
    x = q["x"]
    w = q["w"]
    p = list(z["names"])
    # Smoothly approach zero influence at a sleeve backed by skin.
    radius = q["gap"].clip(0.0, 35.0)
    track = np.zeros_like(w)
    for s in ("l", "r"):
        names = [n + "_" + s for n in ("j_ude_a", "j_ude_b", "j_te", "n_hhiji", "n_hkata")]
        if not all(k in p for k in names):
            continue
        u, f, h, e, c = [p.index(k) for k in names]
        a, b, d = q["pivots"][[u, f, h]]
        arm = length(b - a)
        hand = length(d - b)
        if arm < 80 or hand < 70:
            continue
        axis = (b - a) / arm
        turn = (d - b) / hand
        inside = turn - axis * (turn @ axis)
        if length(inside) < 0.02:
            continue
        inside /= length(inside)
        local = x - b
        along = -local @ axis
        off = local + along[:, None] * axis
        r = length(off)
        edge = off @ inside
        flex = ramp((edge / r.clip(1.0) + 0.25) / 0.65)
        proximal = ramp((along / arm + 0.04) / 0.18) * ramp((0.78 - along / arm) / 0.32)
        corridor = ramp((0.53 - r / arm) / 0.20) * ramp((0.31 - q["dist"] / arm) / 0.15)
        cover = w[:, u] + w[:, c]
        movable = q["free"] * ramp((0.15 - q["extra"]) / 0.12) * ramp((0.24 - q["hanging"]) / 0.21)
        ready = movable * ramp((cover - 0.18) / 0.47) * proximal * corridor * (1.0 - q["rigid"])
        slack = radius / length(local).clip(35.0)
        if mode in ("hinge", "sweep", "all"):
            gain = np.minimum(0.16, 0.75 * slack) * ready
            if mode != "all":
                gain *= flex
            transfer = np.minimum(gain, cover)
            track[:, u] -= transfer * w[:, u] / cover.clip(0.001)
            track[:, c] -= transfer * w[:, c] / cover.clip(0.001)
            track[:, e if mode == "hinge" else f] += transfer
        elif mode in ("stay", "leading"):
            gain = ready * ramp((radius - 1.0) / 6.0) * (flex if mode == "leading" else 1.0)
            target = np.zeros_like(w)
            target[:, u] = 1.0
            track += gain[:, None] * (target - w)
        else:
            raise ValueError(mode)
    return track
