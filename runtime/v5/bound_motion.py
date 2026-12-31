import numpy as np
from body_inputs import asset as body_asset
from scipy.spatial import cKDTree
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from free_response import pack
from free_response import coordinates
from free_response import KEYS
from free_response import evaluate
from free_response import ramp
from gradient_support import stiffness
from material_stencil import stencil
from leg_envelope import derive
from yoke_response import panel
from flex_reserve import bounded
from plate_support import pairs
from plate_support import quantize


def targets(z, q, mode):
    return bounded(z, q, mode, budget=0.8, swept=True)


def sleeve(z, q, field, hinge=0.85, hand=None):
    cap, moment = panel(z, q)
    margin = q["dist"].clip(2.0)
    risk = ramp((moment - 0.40 * margin) / margin.clip(6.0))
    influence = cap * risk
    desired = (q["goal"] - q["w"]) * influence[:, None]
    # A supported cuff has no room to fold. A loose return can follow
    # part of the native elbow helper, according to its available gap.
    elbow = targets(z, q, "hinge") * hinge
    signal = abs(elbow).sum(1)
    scale = np.maximum(cap, ramp(signal / 0.068))
    desired += elbow * (1.0 - influence[:, None])
    if hand is not None:
        cols, ids, amount, delta = hand
        desired[np.ix_(ids, cols)] += amount[:, None] * delta
        scale[ids] = np.maximum(scale[ids], 0.10 * ramp(abs(delta).sum(1) * amount / 0.18))
    if not np.any(scale > 0.0001):
        return 0
    x, t = q["x"], q["t"]
    allowed = q["free"] & (q["rigid"] < 0.01) & (q["extra"] < 0.12) & (q["hanging"] < 0.10)
    distance = cKDTree(x[scale > 0.0001]).query(x, distance_upper_bound=16.0)[0]
    region = allowed & np.isfinite(distance)
    idx = np.flatnonzero(region)
    if not len(idx):
        return 0
    local = t[region[t].any(1)]
    # One solve across both sides of the sleeve and any trim.
    H = stiffness(x, local)[idx][:, idx]
    P = stencil(x, local, 7.0)[idx][:, idx]
    strength = 1.0 + 6.0 * scale[idx]
    rhs = strength[:, None] * desired[idx]
    used = np.any(abs(rhs) > 1.0e-5, axis=0)
    if not used.any():
        return 0
    A = (diags(strength) + 9.0**2 * H + 16.0**2 * P).tocsc()
    inc = splu(A).solve(rhs[:, used])
    moved = abs(inc).sum(1) > 0.002
    field[np.ix_(idx[moved], used)] += inc[moved]
    return int(moved.sum())


def drape(z, q, h, summary, field, space=1.0, lift=0.35):
    if not summary or not set(KEYS) <= set(z["names"]):
        return 0
    cols = [list(z["names"]).index(k) for k in KEYS]
    prior = q["w"]
    mass = prior[:, cols].sum(1)
    if mass.max(initial=0.0) < 0.08:
        return 0
    # The material chart is measured on the unshaped bind. The support
    # cylinder, available space and leg motion are all on the shaped bind.
    xyz, active = coordinates(z, h)
    alias = q["alias"][active]
    count = np.bincount(alias, minlength=len(mass))
    moving = q["free"] & (mass > 0.025) & (count > 0)
    if not moving.any():
        return 0
    p = np.zeros_like(q["x"], dtype=float)
    np.add.at(p, alias, xyz[active])
    p = p[moving] / count[moving, None]
    with np.load(body_asset("rig")) as ref:
        rig = dict(zip(ref["names"], ref["pivots"]))
    hip = rig["j_asi_a_l"][1]
    knee = rig["j_asi_b_l"][1]
    root = rig["j_kosi"][1]
    y = (hip - p[:, 1]) / (hip - knee)
    support = mass[moving]
    rest = prior[np.ix_(moving, cols)] / support[:, None]
    amount, base = evaluate(p, summary, False)
    _, turn = evaluate(p, summary, True)
    # Keep the overall support allocated to each of the three vertical
    # strips near the waist. Release that restriction lower down.
    a = rest.reshape(-1, 3, 6)
    d = base.reshape(-1, 3, 6)
    load = d.sum(2, keepdims=True)
    aligned = np.where(load > 0.03, d * (a.sum(2, keepdims=True) / load.clip(1.0e-8)), a).reshape(-1, 18)
    k = 0.90 * ramp((support - 0.025) / 0.47) * ramp(amount / 0.38)
    proximal = k * ramp((root - p[:, 1]) / (root - knee))
    distal = k * ramp((y - 0.65) / 0.60)
    target = rest + proximal[:, None] * (aligned - rest) + distal[:, None] * (base - aligned)
    # A loose hem cannot be driven like a close skirt. Fade the extra
    # lateral response once the leg can swing without touching it.
    contact = derive(z, dict(q, free=moving))
    clearance = np.zeros(len(mass))
    if contact is not None:
        ids, _, _, leg, zone, pressure, depth, *_ = contact
        clearance[ids] = pressure
    gain = 0.90 * ramp((support - 0.045) / 0.48) * ramp(amount / 0.40) * ramp((y - 0.35) / 0.68)
    gain *= 1.0 - space * (1.0 - clearance[moving])
    turn = turn.reshape(-1, 9, 2)
    across = (turn + 0.08 * (turn - turn[:, :, ::-1])).reshape(-1, 18)
    target = (target + gain[:, None] * (across - target)).clip(0.0, 1.0)
    field[np.ix_(moving, cols)] = target * (support / target.sum(1).clip(1.0e-8))[:, None]
    if contact is not None:
        # Support the front and sides through the knee while a loose
        # train remains free. Blend both hips near the centre of a short
        # panel, where a binary left/right choice introduces a crease.
        x = q["x"][ids]
        forward = x[:, 2] / np.maximum(1.0, np.hypot(x[:, 0], x[:, 2]))
        reach = ramp((depth - 0.58) / 0.53) * ramp((forward + 0.62) / 0.55)
        g = pressure * zone * (lift * (1.0 - ramp((depth - 0.62) / 0.54)) + 0.15 * reach)
        front = ramp((forward - 0.14) / 0.58)
        rise = ramp((depth + 0.34) / 0.47) * (1.0 - ramp((depth - 0.30) / 0.46))
        available = ramp((mass[ids] - 0.05) / 0.28) * ramp((0.16 - q["extra"][ids]) / 0.13)
        load = 0.15 * rise * front * pressure * available
        palette = list(z["names"])
        left, right = [palette.index("j_asi_a_" + s) for s in "lr"]
        half = abs(q["pivots"][left, 0])
        mix = ramp(0.5 + x[:, 0] / (2.0 * max(half, 1.0)))
        response = g[:, None] * leg
        response[:, left] += load * mix
        response[:, right] += load * (1.0 - mix)
        share = field[np.ix_(ids, cols)].sum(1)
        field[np.ix_(ids, cols)] *= 1.0 - (g + load)[:, None]
        field[ids] += response * share[:, None]
        # Measure the hem against the shaped joints in the fitted frame.
        # A shortened palette can still use the original hip response.
        if "j_asi_b_l" in palette:
            from skirt_span import rotate

            hip = q["pivots"][left, 1]
            knee = q["pivots"][palette.index("j_asi_b_l"), 1]
            rotate(q, field, cols, hip, knee, half, 0.50)
    return int(moving.sum())


def apply(z, q, h, summary, slot, report, *, space=1.0, hinge=0.85, lift=0.35, hand=None):
    field = q["w"].copy()
    panel_count = drape(z, q, h, summary, field, space, lift)
    arm_count = 0
    if slot == "_top":
        arm_count = sleeve(z, q, field, hinge) if hand is None else sleeve(z, q, field, hinge, hand=hand)
    report["palmSupports"] = 0 if hand is None else len(hand[1])
    change = abs(field - q["w"]).sum(1) > 1.0e-6
    if np.any(change & ~q["free"]):
        raise ValueError("Changed a pinned material address")
    old = z["w"][q["head"]].copy()
    if change.any():
        old[change] = pack(field[change].clip(0.0, 1.0))
    stage = dict(z, w=old[q["alias"]])
    # A hem or bonded trim may be part of the same connected surface.
    # Use a common set of byte weights even at a turned seam.
    contact = pairs(q)
    result = quantize(stage, q, contact)
    report["freePanelVertices"] = panel_count
    report["sleeveVertices"] = arm_count
    report["linkedCorners"] = int(np.any(stage["w"] != result["w"], axis=1).sum())
    return result
