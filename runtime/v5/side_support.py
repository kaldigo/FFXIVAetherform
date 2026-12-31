import numpy as np
from panel_support import pack
from panel_support import ramp


def sides(z, query, labels, include_mixed=False):
    src = z["parent"][z["source"][z["active"]]]
    face = labels[src]
    t = query["t"]
    x = query["x"]
    # Include every incident chart corner. Opposite votes are a hard veto.
    pos, neg, other = np.zeros((3, len(x)), bool)
    pos[t[face == 1]] = True
    neg[t[face == -1]] = True
    other[t[face == 0]] = True
    value = pos.astype(np.int8) - neg.astype(np.int8)
    if not include_mixed:
        value[other] = 0
    value[~query["free"]] = 0
    return value


def boot_ownership(z, query, labels, report):
    """Redirect only generated leg support on unambiguous boot panels.

    Use source ownership on the reconstructed triangles. A boot can extend
    across the centre line. Neither position nor distance to a calf is an
    ownership signal. Work on the final packed bytes so regularisation
    cannot introduce contralateral support again.
    """
    side = sides(z, query, labels)[query["alias"]]
    columns = {k: i for i, k in enumerate(z["names"])}
    region = query["region"]
    weights = z["w"]
    result = weights.copy()
    missing = 0
    for sign, home, other in ((1, "l", "r"), (-1, "r", "l")):
        ids = np.flatnonzero(side == sign)
        if not len(ids):
            continue
        for bone, i in columns.items():
            if region[i] != "leg" + other or not bone.endswith("_" + other):
                continue
            j = columns.get(bone[:-1] + home)
            if j is None or region[j] != "leg" + home:
                missing += int(np.count_nonzero(weights[ids, i]))
                continue
            # Each row already sums to 255. A rename or merge preserves
            # both that sum and the eight-influence limit without rounding.
            result[ids, j] += weights[ids, i]
            result[ids, i] = 0
    changed = np.any(result != weights, axis=1)
    report["legOwnership"] = dict(
        assigned=int(np.count_nonzero(side)), corrected=int(changed.sum()), unpaired=missing
    )
    return dict(z, w=result) if changed.any() else z


def tube_floor(q, z, side, leg, analysis, loose, strength):
    """A loose cuff can share response, but cannot change its driving leg.

    Only restore independent movement on stiff panels where a corner would
    be driven primarily by the opposite leg after the usual flare taper.
    Use the full source island, including mirrored UV seams, to prevent
    a second hinge immediately beside that corner.
    """
    if not loose.any():
        return strength
    names = list(z["names"])
    w = q["w"]
    opposite = np.zeros(len(side))
    for sign, suffix in ((1, "_r"), (-1, "_l")):
        cols = leg & np.array([k.endswith(suffix) for k in names])
        opposite += w[:, cols].sum(1) * (side == sign)
    candidates = (
        (opposite * (1.0 - strength) > 0.5) & (loose > 0.0) & (q["extra"] < 0.05) & (q["hanging"] < 0.05)
    )
    if not candidates.any():
        return strength
    t = q["t"]
    src = z["parent"][z["source"][z["active"]]]
    island = analysis["island"][analysis["t"][src, 0]]
    stiff = (analysis["kind"][src] == 3) & (analysis["legSide"][src] != 0)
    region = np.unique(island[stiff & candidates[t].any(1)])
    if not len(region):
        return strength
    inside = np.zeros(len(side), bool)
    inside[t[np.isin(island, region)]] = True
    inside[t[analysis["kind"][src] == 1]] = False
    rig = dict(zip(q["body"]["rigNames"], q["body"]["bind"][:, :3, 3]))
    height = np.mean([rig["j_asi_c_" + s][1] for s in "lr"])
    ankle = np.mean([rig["j_asi_d_" + s][1] for s in "lr"])
    v = (height - q["x"][:, 1]) / max(10.0, height - ankle)
    return np.maximum(strength, inside * (q["hanging"] < 0.05) * ramp((v + 0.05) / 0.24))


def oriented(q, z, labels, method, analysis=None):
    name = list(z["names"])
    leg = np.array([k.startswith(("j_asi", "iv_daitai", "ya_daitai")) for k in name])
    if not leg.any() or not np.any(labels):
        return z
    side = sides(z, q, labels, include_mixed=method != "strict")
    w = q["w"]
    x = q["x"]
    dst = w.copy()
    # Below the upper thigh, two separate trouser tubes need independent
    # motion. The support changes smoothly towards the shared pelvis.
    hip = np.mean([q["pivots"][name.index("j_asi_a_" + k), 1] for k in "lr"])
    knee = np.mean([q["pivots"][name.index("j_asi_b_" + k), 1] for k in "lr"])
    strength = ramp((hip - x[:, 1]) / (0.45 * max(1.0, hip - knee)))
    strength *= ramp((w[:, leg].sum(1) - 0.45) / 0.40)
    if method in ("flare", "soft", "give", "stretch", "cuff", "tube"):
        # A cuff extending between the ankles can be wide enough for its
        # inner wall to travel through the opposite calf. Preserve some
        # shared motion only at the loose opening, well below the knee.
        ankle = np.mean([q["pivots"][name.index("j_asi_d_" + k), 1] for k in "lr"])
        lower = ramp(((knee - x[:, 1]) / max(1.0, knee - ankle) - 0.28) / 0.42)
        loose = ramp((q["gap"] - 8.0) / 20.0)
        strength *= (
            1.0
            - lower * loose * dict(flare=1.0, soft=0.7, give=0.45, stretch=0.25, cuff=1.0, tube=1.0)[method]
        )
        if method == "tube":
            strength = tube_floor(q, z, side, leg, analysis, lower * loose, strength)
        if method == "cuff":
            down = (hip - x[:, 1]) / max(1.0, hip - knee)
            strength *= 0.70 + 0.30 * ramp((down - 0.35) / 0.28)
    if method in ("seated", "saddle", "joined", "mouth"):
        # Above the actual separation of the legs the crotch and its
        # lining can have distinct corner attributes at coincident sites.
        # A split at that boundary is not an independent trouser leg.
        down = (hip - x[:, 1]) / max(1.0, hip - knee)
        width = abs(q["pivots"][name.index("j_asi_a_l"), 0] - q["pivots"][name.index("j_asi_a_r"), 0]) * 0.5
        offset = abs(x[:, 0]) / max(1.0, width)
        if method == "seated":
            strength *= ramp((down - 0.38) / 0.30)
        elif method == "saddle":
            strength *= 1.0 - (1.0 - ramp((down - 0.42) / 0.24)) * (1.0 - ramp((offset - 0.04) / 0.34))
        else:
            from scipy.spatial import cKDTree

            # Measure the distance to opposing supported material, even
            # across disconnected UV charts. Give ownership back to
            # separate limbs below the crotch.
            nearby = np.ones(len(x))
            for sign in (1, -1):
                this = (side == sign) & (down < 0.72)
                inverse = side == -sign
                if this.any() and inverse.any():
                    d = cKDTree(x[inverse]).query(x[this])[0]
                    nearby[this] = ramp((d / width - 0.025) / 0.38)
            strength *= np.maximum(nearby, ramp((down - 0.44) / 0.25))
            if method == "mouth":
                strength *= np.maximum(ramp((down - 0.44) / 0.29), ramp((offset - 0.12) / 0.40))
    valid = (side != 0) & (strength > 0.0) & (q["extra"] < 0.05)
    if not valid.any():
        return z
    for ident, suffix in ((1, "_l"), (-1, "_r")):
        ids = np.flatnonzero(valid & (side == ident))
        columns = [
            j for j, k in enumerate(name) if leg[j] and not k.endswith(suffix) and k[:-2] + suffix in name
        ]
        if not len(ids) or not columns:
            continue
        aim = [name.index(name[j][:-2] + suffix) for j in columns]
        foreign = np.ix_(ids, columns)
        home = np.ix_(ids, aim)
        delta = w[foreign] * strength[ids, None]
        dst[foreign] -= delta
        dst[home] += delta
        # A separate test of using the underlying leg for the bend amount.
        # Never project from a closer point on the other limb.
        if method in ("direct", "lift", "taper"):
            target = q["goal"]
            own = np.array([k.endswith(suffix) and leg[i] for i, k in enumerate(name)])
            share = target[:, own].sum(1)
            cnt = dst[:, own].sum(1)
            a = target[np.ix_(ids, own)] * (cnt[ids] / share[ids].clip(0.0001))[:, None]
            lift = {"direct": 1.0, "lift": 0.6, "taper": 0.85}[method]
            influence = lift * strength[ids] * ramp((share[ids] - 0.65) / 0.28)
            if method == "taper":
                influence *= ramp((65.0 - q["dist"][ids]) / 45.0)
            dst[np.ix_(ids, own)] += influence[:, None] * (a - dst[np.ix_(ids, own)])
    out = z["w"][q["head"]].copy()
    changed = np.max(abs(w - dst), axis=1) > 1.0e-8
    if not changed.any():
        return z
    out[changed] = pack(dst[changed].clip(0.0, 1.0))
    return dict(z, w=out[q["alias"]])
