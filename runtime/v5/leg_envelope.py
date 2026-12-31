import numpy as np
from free_response import ramp
from free_response import KEYS
from unbend import length


def derive(z, q):
    palette = list(z["names"])
    if not set(KEYS) <= set(palette):
        return
    panel = np.array([palette.index(n) for n in KEYS])
    prior = q["w"]
    mass = prior[:, panel].sum(1)
    idx = np.flatnonzero((mass > 0.02) & q["free"] & (q["extra"] < 0.2))
    if not len(idx):
        return
    x = q["x"][idx]
    w = prior[idx]
    rig = dict(zip(q["body"]["rigNames"], q["body"]["bind"][:, :3, 3]))
    axes = ["j_asi_" + k + "_" for k in "abcd"]
    a, b, c, d = [np.stack([rig[k + s] for s in "lr"]) for k in axes]
    half = np.mean(abs(a[:, 0]))
    hip = a[:, 1].mean()
    knee = b[:, 1].mean()
    ankle = d[:, 1].mean()
    scale = hip - knee
    if scale < 150.0 or knee < ankle + 150.0 or half < 20.0:
        raise ValueError("Unexpected leg proportions")
    stride = (hip - x[:, 1]) / scale
    distal = (knee - x[:, 1]) / (knee - ankle)
    shaft = ramp((stride - 0.72) / 0.52)
    sign = (x[:, 0] < 0).astype(int)
    pillar = (
        a[sign]
        + (b[sign] - a[sign]) * stride.clip(0.0, 1.0)[:, None]
        + (d[sign] - b[sign]) * distal.clip(0.0, 1.0)[:, None]
    )
    gap = (x - pillar)[:, [0, 2]]
    lateral = abs(x[:, 0]) / half
    outside = ramp((lateral - 0.12) / 1.15)
    exposure = ramp((stride + 0.025) / 0.42)
    free = exposure * ramp((mass[idx] - 0.03) / 0.36) * ramp((0.16 - q["extra"][idx]) / 0.13)
    # Construct a movable leg support at the same height, independent
    # of incidental folds, trim offsets or which surface is closest.
    stand = np.zeros_like(w)
    for k, s in enumerate("lr"):
        ids = [palette.index(j + s) for j in axes[:3]]
        live = (sign == k).astype(float)
        stand[:, ids[0]] = live * (1.0 - shaft)
        stand[:, ids[1]] = live * shaft * (1.0 - shaft) * 0.75
        stand[:, ids[2]] = live * shaft * (0.25 + 0.75 * shaft)
    # Use the final AF limb radii rather than the original body's width.
    body = q["body"]
    sx = body["x"]
    y = (hip - sx[:, 1]) / scale
    lower = np.isin(body["names"], [k + s for k in axes[:3] for s in "lr"])
    handle = body["w"][:, lower].sum(1) > 0.45
    radius = []
    levels = np.linspace(0.0, 2.0, 17)
    for depth in levels:
        active = (abs(y - depth) < 0.115) & handle
        if not active.any():
            radius.append(np.nan)
            continue
        s = sx[active]
        radius.append(np.percentile(np.hypot(abs(s[:, 0]) - half, s[:, 2]), 85.0))
    radius = np.asarray(radius)
    valid = np.isfinite(radius)
    if not valid.any():
        return
    slack = length(gap) - np.interp(stride, levels[valid], radius[valid])
    proximity = ramp((0.40 * scale - slack) / (0.35 * scale))
    zone = free * outside
    return idx, w, panel, stand, zone, proximity, stride, shaft, lateral, mass[idx]
