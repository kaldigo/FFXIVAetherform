import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from shell_fit import unique
from material_stencil import stencil
from flank_gauge import gauge
from free_response import ramp
from unbend import length
from unbend import normal


def bare_arm(x, t, shoulder, elbow):
    """How much of the upper arm can brush the bodice when lowered?"""
    arm = elbow - shoulder
    size = np.linalg.norm(arm)
    if size < 80.0:
        return 0.0
    triangles = x[t]
    local = triangles.mean(1) - shoulder
    along = local @ arm / (size * size)
    distance = length(local - along[:, None] * arm) / size
    use = ramp((along - 0.45) / 0.15) * ramp((1.0 - along) / 0.15) * ramp((0.45 - distance) / 0.15)
    # Use area rather than face counts. A small trim on an otherwise
    # bare arm should not classify it as a full sleeve.
    cover = 0.5 * (length(normal(triangles)) @ use) / (size * size)
    return float(1.0 - ramp(np.asarray(cover / 0.15)))


def envelope(x, requested, locked, rate=0.16):
    # Each stationary point limits neighbours on the same panel, across
    # a UV split and on nearby trim. Never pull an outer return farther
    # inward than the room available on the backing plus the taper.
    head, alias = unique(x.round(6))
    p = x[head]
    cap = np.full(len(p), np.inf)
    np.minimum.at(cap, alias, requested)
    if len(locked):
        stationary = np.unique(alias[locked])
        distance = cKDTree(p[stationary]).query(p)[0]
        cap *= ramp((distance - 12.0) / 18.0)
        cap[stationary] = 0.0
    live = np.flatnonzero(cap > 0.001)
    if len(live) and len(p) > 1:
        distance, idx = cKDTree(p).query(p[live], k=min(len(p), 40))
        cap[live] = np.min(cap[idx] + rate * distance, axis=1)
    return cap[alias]


def rib_ease(z, b, h, fixed, routes):
    """Preserve breathing room while limiting surplus under a bare arm."""
    from shell_fit import vd
    from panel_response import coordinates
    from fit import stock

    joints = dict(zip(b["rigNames"], b["bind"][:, :3, 3]))
    x = z["x"]
    t = z["t"][z["active"]]
    zero = np.zeros(len(x))
    room = zero.copy()
    for side, sign in [("l", 1.0), ("r", -1.0)]:
        if any(k + side not in joints for k in ("j_asi_a_", "j_ude_a_", "j_ude_b_")):
            continue
        hip = joints["j_asi_a_" + side][1]
        shoulder = joints["j_ude_a_" + side]
        width = abs(shoulder[0])
        height = shoulder[1] - hip
        if height < 180.0 or width < 50.0:
            continue
        open_side = bare_arm(x, t, shoulder, joints["j_ude_b_" + side])
        if open_side <= 0.0:
            continue
        u = x[:, 0] * sign / width
        y = (x[:, 1] - hip) / height
        # The forearm passes the lower ribs as the shoulder comes
        # forward to sit. Ease off before reaching the waistband.
        room += (
            open_side
            * ramp((y - 0.20) / 0.22)
            * ramp((1.02 - y) / 0.21)
            * ramp((u - 0.33) / 0.44)
            * ramp((1.6 - u) / 0.5)
        )
    selected = np.flatnonzero(room > 0.0001)
    if not len(selected):
        return zero
    cloud = b["x"][b["t"]]
    dist, i, bc, _, normals, gap = vd.surface(x[selected], cloud, vd.normals(cloud))
    core = [k.startswith(("j_sebo", "j_kosi", "j_sako", "iv_fukubu", "ya_fukubu")) for k in b["names"]]
    mass = (b["w"][:, core].sum(1)[b["t"][i]] * bc).sum(1)
    out = normals[:, 0] * np.sign(x[selected, 0])
    source, live = coordinates(z, h)
    clearance = vd.surface(source[selected], stock, vd.normals(stock))[-1]
    # Limit the request to the surplus over 60% of the authored ease
    # and 1.4 mm of local space, even on a fully exposed arm.
    headroom = (gap - np.maximum(1.4, 0.60 * clearance)).clip(0.0) / (out + 0.1).clip(0.30)
    allowed = (
        8.0
        * room[selected]
        * ramp((out - 0.2) / 0.53)
        * ramp((mass - 0.3) / 0.5)
        * ramp((38.0 - dist) / 22.0)
    )
    requested = zero.copy()
    requested[selected] = np.minimum(allowed, headroom) * live[selected]
    locked = z["sample"][fixed][z["sw"][fixed] > 1.0e-8]
    for route in routes:
        if route["kind"] == "rigid-shell":
            held = np.isin(z["parent"][z["source"]], route["faces"])
            locked = np.r_[locked, z["t"][held].ravel()]
    return envelope(x, requested, locked) * np.sign(x[:, 0])


def transport(z, pins, requested):
    x = z["x"]
    head, alias = unique(x.round(6))
    p = x[head]
    triangles = alias[z["t"][z["active"]]]
    fixed = z["sample"][pins][z["sw"][pins] > 1.0e-8]
    goal = requested[head]
    free = abs(goal) > 0.00001
    free[alias[fixed]] = False
    if not free.any():
        return np.zeros(len(x))
    # Include stationary rows near the affected material to taper into
    # its attachments. Only mobile points are unknowns in this solve.
    close = cKDTree(p[free]).query(p, distance_upper_bound=80.0)[0]
    cells = triangles[np.isfinite(close[triangles]).any(1)]
    links = stencil(p, cells, 5.0)
    ids = np.flatnonzero(free)
    system = eye(len(ids)) + 25.0 * links.tocsr()[ids][:, ids]
    amount = np.zeros(len(p))
    amount[ids] = splu(system.tocsc()).solve(goal[ids])
    return amount[alias]


def calibrate(z, r, h, b, pin, order, *, bodice=None):
    from material_policy import conditions, feasible

    basis = gauge(dict(z, skinPins=pin), h, b, "scale")
    if basis is None and bodice is None:
        return z
    fixed = np.r_[pin, z.get("slotPins", np.empty(0, int))]
    # Reserve some of the extra room for the shaped hip and the
    # moving leg. Returning all the way to stock can pinch a turn.
    amount = np.zeros(len(z["x"]))
    if basis is not None:
        goal, weight = basis
        amount = transport(z, fixed, (0.65 * goal) * weight)
    if bodice is not None:
        side = rib_ease(dict(z, skinPins=pin), b, h, fixed, bodice)
        order["underarmTaper"] = float(np.max(abs(side), initial=0.0))
        # Do not add two displacements in the transition at the waist.
        amount = np.where(abs(side) > abs(amount), side, amount)
    peak = float(abs(amount).max(initial=0.0))
    if peak <= 0.05:
        return z
    trial = dict(z, x=z["x"].copy())
    trial["x"][:, 0] -= amount
    # Preserve the same faces, attachments, UVs and layer order.
    old = conditions(z, r, pin, b)
    new = conditions(trial, r, pin, b)
    accept = feasible(old, new)
    order["lateralTaper"] = dict(
        accepted=bool(accept),
        peak=peak,
        points=int((abs(amount) > 0.05).sum()),
        change=(new[0] - old[0]).tolist(),
    )
    return trial if accept else z
