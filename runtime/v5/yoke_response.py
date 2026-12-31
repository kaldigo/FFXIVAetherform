import numpy as np
from free_response import ramp
from unbend import length


def panel(z, q):
    x = q["x"]
    target = q["goal"]
    w = q["w"]
    palette = list(z["names"])
    proximity = np.zeros(len(x))
    motion = np.zeros(len(x))
    for side in ("l", "r"):
        arm = "j_ude_a_" + side
        fore = "j_ude_b_" + side
        if arm not in palette or fore not in palette:
            continue
        a, b = q["pivots"][[palette.index(arm), palette.index(fore)]]
        scale = length(b - a)
        if scale < 80.0:
            continue
        axis = (b - a) / scale
        ray = x - a
        s = ray @ axis / scale
        dist = length(ray - axis * (s * scale)[:, None]) / scale
        # A cap can be carried partly by the derivative shoulder joint.
        caps = [
            i
            for i, k in enumerate(palette)
            if k.endswith("_" + side) and k.startswith(("j_ude_a_", "iv_nitou", "n_hkata_"))
        ]
        skin = target[:, caps]
        cloth = w[:, caps]
        coverage = ramp((skin.sum(1) - 0.015) / 0.28)
        coverage *= ramp((cloth.sum(1) + skin.sum(1) - 0.14) / 0.55)
        # The converse matters under the axilla. On a broad rib cage
        # the target can have almost no upper-arm support while the
        # garment still rotates with it. Measure the actual load surplus
        # in the selected rig, within the same shoulder envelope.
        torso = target[:, q["region"] == "upper"].sum(1)
        surplus = ramp((cloth.sum(1) - skin.sum(1) - 0.02) / 0.13)
        coverage = np.maximum(coverage, surplus * ramp((torso - 0.38) / 0.42))
        bounds = ramp((s + 0.37) / 0.29) * ramp((0.84 - s) / 0.36) * ramp((0.64 - dist) / 0.22)
        local = coverage * bounds
        proximity = np.maximum(proximity, local)
        # Common translation cancels. The relative excursion is bounded
        # by the discrepancy in arm load times the radius of the swing.
        mismatch = abs((skin - cloth).sum(1))
        spread = abs(skin - cloth).sum(1)
        swing = (0.68 * mismatch + 0.32 * spread) * length(ray)
        motion = np.maximum(motion, local * swing)
    proximity *= ramp((0.18 - q["extra"]) / 0.17) * ramp((0.25 - q["hanging"]) / 0.23)
    proximity *= ramp((q["gap"] + 1.0) / 3.0) * ramp((56.0 - q["dist"]) / 23.0)
    proximity *= q["free"] * (1.0 - q["rigid"])
    return proximity, motion
