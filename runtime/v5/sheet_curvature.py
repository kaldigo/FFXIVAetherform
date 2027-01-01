import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from free_response import ramp
from free_response import KEYS
from free_response import pack
from material_stencil import stencil
from plate_support import pairs
from skirt_span import measure
from unbend import normal
from unbend import unit
from unbend import length
from unbend import dot


def tangent(x, t):
    # Match the slope on the two sides after unfolding one edge.
    side = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, inv, c = np.unique(np.sort(side, axis=1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    idx = np.argsort(inv, kind="stable")
    idx = idx[c[inv[idx]] == 2].reshape(-1, 2)
    edge = side[idx[:, 0]]
    j, k = edge.T
    other = t[idx // 3, (idx + 2) % 3]
    vec = x[k] - x[j]
    width = length(vec)
    rel = x[other] - x[j, None]
    u = np.einsum("ik,ijk->ij", vec, rel) / np.maximum(1.0e-7, width**2)[:, None]
    alt = length(rel - u[:, :, None] * vec[:, None])
    n = unit(normal(x[t]))
    cos = dot(n[idx[:, 0] // 3], n[idx[:, 1] // 3])
    shape = (width > 0.10) & (cos > 0.18) & (alt.min(1) > 0.015)
    ix = np.c_[edge, other][shape]
    u = u[shape]
    alt = alt[shape]
    width = width[shape]
    r = 1.0 / alt.clip(0.35)
    # This operator annihilates a linear gradient across the hinge.
    value = np.c_[((u - 1.0) * r).sum(1), -(u * r).sum(1), r]
    value *= np.sqrt(np.clip(width / 12.0, 0.1, 2.0) * ramp((cos[shape] - 0.18) / 0.55))[:, None]
    return coo_matrix(
        (value.ravel(), (np.arange(len(ix)).repeat(4), ix.ravel())), shape=(len(ix), len(x))
    ).tocsr()


def support(z, q, w, gain=0.56, opening=0.88):
    if not set(KEYS) <= set(z["names"]):
        return w
    if q["hanging"].max(initial=0.0) <= 0.2:
        return w
    x = q["x"]
    rig = dict(zip(q["body"]["rigNames"], q["body"]["bind"][:, :3, 3]))
    hip, knee, ankle = [np.mean([rig["j_asi_" + j + "_" + s][1] for s in "lr"]) for j in "abd"]
    half = abs(rig["j_asi_a_l"][0])
    names = list(z["names"])
    cols = [names.index(k) for k in KEYS]
    mass = w[:, cols].sum(1)
    wrap, lower = measure(x, q["t"], mass, hip, knee, half)
    permitted = q["free"] & (q["rigid"] < 0.01) & (q["extra"] < 0.1)
    radial = np.maximum(1.0, np.hypot(x[:, 0], x[:, 2]))
    # The thigh lifts the front of the skirt as the hip flexes. Share a
    # small fraction of the hanging support across the two thighs, with
    # a smooth switch at centre front. Let the hem and hard trim swing.
    result = w
    thighs = ["j_asi_a_l", "j_asi_a_r"]
    if hip > knee + 150.0 and all(k in names for k in thighs):
        axis = 0.5 * (rig[thighs[0]][0] + rig[thighs[1]][0])
        radius = abs(rig[thighs[0]][0] - axis)
        along = (hip - x[:, 1]) / (hip - knee)
        lift = 0.14 * ramp((along + 0.13) / 0.27) * ramp((0.68 - along) / 0.40)
        lift *= ramp((q["hanging"] - 0.04) / 0.42) * ramp((x[:, 2] / radial - 0.12) / 0.44)
        use = np.flatnonzero(permitted & (mass > 0.0) & (lift > 0.0001))
        if radius > 20.0 and len(use):
            result = w.copy()
            side = ramp(0.5 + (x[use, 0] - axis) / (2.0 * radius))
            delta = w[np.ix_(use, cols)] * lift[use, None]
            result[np.ix_(use, cols)] -= delta
            result[np.ix_(use, [names.index(k) for k in thighs])] += np.c_[side, 1.0 - side] * delta.sum(
                1, keepdims=True
            )
    if lower < 1.0e-5:
        return result
    # Closed garments turn around the hip. On a tabard the ends are
    # free to swing behind and the side chains should do less work.
    tight = ramp(np.asarray((wrap - 0.7) / 0.27)) * ramp(np.asarray((lower - 0.08) / 0.25))
    depth = (knee - x[:, 1]) / max(knee - ankle, 1.0)
    # A bent knee sweeps the calf backwards. Sharing the side chain
    # there pulls the back panel through it. Leave the upper calf on
    # the rear chain and share the swing only towards the ankle.
    tail = ramp((depth - 0.50) / 0.38)
    lat = np.abs(x[:, 0]) / radial
    rear = ramp((-x[:, 2] / radial + 0.25) / 0.65)
    y = tail * ramp((mass - 0.2) / 0.6) * rear
    transfer = float(gain) * tight * y * ramp((lat - 0.48) / 0.36)
    reach = ramp((depth + 0.50) / 0.76)
    angle = np.arctan2(x[:, 0], -x[:, 2])
    centre = reach * ramp((1.40 - abs(angle)) / 0.59) * ramp((mass - 0.38) / 0.48)
    i = np.flatnonzero(permitted & ((transfer > 1.0e-6) | (centre > 0.0001)))
    if not len(i):
        return result
    if result is w:
        result = w.copy()
    val = result[np.ix_(i, cols)].reshape(-1, 3, 3, 2)
    step = val[:, 2] * transfer[i, None, None]
    val[:, 1] += step
    val[:, 2] -= step
    if opening:
        side = ramp(0.5 + 0.5 * angle[i] / opening)
        share = centre[i, None] * (val[:, 2].sum(2) * side[:, None] - val[:, 2, :, 0])
        val[:, 2, :, 0] += share
        val[:, 2, :, 1] -= share
    result[np.ix_(i, cols)] = val.reshape(-1, len(cols))
    return result


def medial(z, q, w):
    # The nearest limb can change across a central seam. At the saddle
    # the AF projection already blends both legs and the pelvis. Restore
    # this support in close fabric without dragging a free panel along.
    rig = dict(zip(q["body"]["rigNames"], q["body"]["bind"][:, :3, 3]))
    if any(k not in rig for k in ("j_asi_a_l", "j_asi_a_r", "j_asi_b_l", "j_asi_b_r")):
        return w
    hip, knee = [np.mean([rig["j_asi_" + j + "_" + s] for s in "lr"], axis=0) for j in "ab"]
    half = abs(rig["j_asi_a_l"][0] - hip[0])
    if half < 20.0 or hip[1] - knee[1] < 150.0:
        return w
    x = q["x"]
    below = (hip[1] - x[:, 1]) / (hip[1] - knee[1])
    centre = abs(x[:, 0] - hip[0]) / half
    load = ramp((1.05 - centre) / 0.82) * ramp((below + 0.05) / 0.14) * (1.0 - ramp((below - 0.26) / 0.23))
    load *= ramp((17.0 - q["dist"]) / 10.0) * ramp((0.25 - q["hanging"]) / 0.19)
    # Body-backed cloth can use the full carrier. An overlay already
    # rides its backing, so avoid pulling the two sides apart here.
    load *= 1.0 - 0.35 * ramp((1.0 - q["driven"]) / 0.85)
    free = q["free"] & (q["rigid"] < 0.01) & (q["extra"] < 0.1)
    load *= free
    # A short panel can wrap both thighs along the front, yet ride a
    # single thigh on the outside. In that band extend the local AF
    # support continuously into the first hinge. Release it below the hip.
    front = ramp((x[:, 2] / np.hypot(x[:, 0], x[:, 2]).clip(1.0) - 0.28) / 0.5)
    upper = ramp((below + 0.10) / 0.27) * (1.0 - ramp((below - 0.32) / 0.40))
    lateral = ramp((centre + 0.5 * front - 0.62) / 0.99) * upper
    lateral *= ramp((64.0 - q["dist"]) / 46.0) * ramp((q["hanging"] - 0.015) / 0.38)
    lateral *= free
    amount = np.maximum(0.82 * load, 0.65 * lateral)
    # Release single-thigh support as more of a skirt hangs below the
    # knee. A long hem needs to swing across both legs as a sheet.
    if np.any(q["hanging"] > 0.20):
        _, lower = measure(x, q["t"], q["hanging"], hip[1], knee[1], half)
        # Near the waist the fitted backing can remain with a single
        # thigh even when another part of this garment reaches the knee.
        descent = ramp((below - 0.08) / 0.30)
        wrapped = ramp((centre - 0.56) / 0.83)
        ease = ramp((q["dist"] - 9.0) / 26.0)
        backing = (1.0 - descent) * (1.0 - ease) * np.maximum(wrapped, 1.0 - ramp(q["hanging"] / 0.18))
        amount *= 1.0 - 0.8 * ramp(np.asarray((lower - 0.05) / 0.35)) * (1.0 - backing)
        root = backing * ramp((below + 0.18) / 0.24) * ramp((q["hanging"] - 0.10) / 0.35)
        amount = np.maximum(amount, 0.48 * root * free)
    # Fade directly into the AF carrier along a sewn skin boundary.
    # Other layers keep their backing response. Only query the near,
    # unpinned cloth, using actual nonzero support of each skin pin.
    pins = z.get("skinPins", ())
    if len(pins):
        edge = upper * ramp((centre - 0.42) / 0.56) * ramp((8.0 - q["dist"]) / 6.0)
        edge *= ramp((0.17 - q["hanging"]) / 0.13) * ramp((q["chain"] - 0.60) / 0.32)
        edge *= 1.0 - ramp(q["driven"] / 0.85)
        near = np.flatnonzero(free & (edge > 0.0))
        if len(near):
            from scipy.spatial import cKDTree

            locked = z["sample"][pins][z["sw"][pins] > 1.0e-8]
            if len(locked):
                d = cKDTree(z["x"][locked]).query(x[near], distance_upper_bound=26.0)[0]
                amount[near] += (1.0 - amount[near]) * 0.90 * edge[near] * ramp((26.0 - d) / 16.0)
    return w + amount[:, None] * (q["goal"] - w)


def coupled(w, proposed, links, eligible):
    """Keep every equal linked pair equal, including a linked immobile corner."""
    if not len(links):
        return proposed
    i, j = links.T
    fixed = np.all(w[i] == w[j], axis=1)
    i, j = i[fixed], j[fixed]
    if not len(i):
        return proposed
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(w), len(w)))
    _, part = connected_components(graph, directed=False)
    live = np.unique(np.r_[i, j])
    _, key, size = np.unique(part[live], return_inverse=True, return_counts=True)
    movable = np.bincount(key, weights=~eligible[live]) == 0
    temp = np.zeros((len(size), w.shape[1]))
    np.add.at(temp, key, proposed[live])
    common = (temp / size[:, None])[key]
    proposed[live] = np.where(movable[key, None], common, w[live])
    return proposed


def trunk_hold(names, q):
    """Retain close, non-draping layers' original shared spine response."""
    columns = [i for i, k in enumerate(names) if k == "j_kosi" or k.startswith("j_sebo_")]
    load = ramp((q["w"][:, columns].sum(1) - 0.70) / 0.30)
    return 0.5 * load * (1.0 - ramp(q["hanging"] / 0.15)) * ramp((16.0 - q["dist"]) / 9.0)


def isolated(z, q, h):
    """Find small stand-alone raised parts carried by one local frame."""
    if "island" not in h or not len(q["t"]):
        return []
    parent = z["parent"][z["source"][z["active"]]]
    group = h["island"][h["t"][parent, 0]]
    t = q["t"]
    live, n = np.unique(group, return_counts=True)
    if len(live) < 2:
        return []
    # Single-point joins and welded copies cannot be separated.
    occ = np.bincount(t.ravel(), minlength=len(q["x"]))
    order = np.argsort(group, kind="stable")
    out = []
    for face in np.split(order, np.cumsum(n[:-1])):
        if len(face) < 4 or (h["support"][parent[face]] == 0).any():
            continue
        i, c = np.unique(t[face], return_counts=True)
        if len(i) < 5 or not (occ[i] == c).all() or not q["free"][i].all():
            continue
        if (q["hanging"][i] > 0.05).any() or (q["rigid"][i] > 0.01).any() or (q["extra"][i] > 0.1).any():
            continue
        extent = np.ptp(q["x"][i], axis=0)
        if np.linalg.norm(extent) > 90.0 or q["dist"][i].min() < 8.0:
            continue
        w = q["w"][i]
        mean = w.mean(0)
        if (mean > 0.05).sum() > 3 or 0.5 * abs(w - mean).sum(1).max() > 0.22:
            continue
        out.append(i)
    return out


def root_frame(x, t, w, i, lo, hi):
    """A cuff or piping follows along its length. A dangling detail with
    a single small joint rides its parent at that joint instead."""
    from shell_fit import vd

    extent = np.linalg.norm(np.ptp(x[i], axis=0))
    if extent < 8.0:
        return
    near = ((hi >= x[i].min(0) - 8.0) & (lo <= x[i].max(0) + 8.0)).all(1)
    other = t[near]
    other = other[~np.isin(other, i).any(1)]
    if not len(other):
        return
    shell = x[other]
    d, f, bc, *_ = vd.surface(x[i], shell, vd.normals(shell))
    if d.min() > 2.5 or d.max() < 0.35 * extent:
        return
    at = i[d <= d.min() + 2.0]
    if np.linalg.norm(np.ptp(x[at], axis=0)) > 0.20 * extent:
        return
    base = np.einsum("ij,ijk->ik", bc, w[other[f]])
    mass = np.exp(-d / 1.6)
    pivot = mass @ base / mass.sum()
    # Reject attachments spanning independent joint frames.
    if abs(pivot - w[i]).sum(1).max() > 0.40:
        return
    if abs(base[d <= d.min() + 2.0] - pivot).sum(1).max() > 0.12:
        return
    return pivot


def anchored(z, q, h, new, report):
    if h is None:
        return
    pieces = isolated(z, q, h)
    if not pieces:
        return
    x, t = q["x"], q["t"]
    raw = x[t]
    lo, hi = raw.min(1), raw.max(1)
    count = 0
    for i in pieces:
        pivot = root_frame(x, t, q["w"], i, lo, hi)
        if pivot is None:
            continue
        new[i] = pivot
        count += 1
    if count:
        report["jointDetails"] = count


def shared_hang(q, w, mask):
    # Match three corners with coherent offsets, including turned hems.
    # Two nearest points alone can be on different pleats or different legs.
    eligible = mask & (q["hanging"] > 0.55)
    if not eligible.any():
        return w
    links = pairs(q, 28.0)
    if not len(links):
        return w
    a, b = links.T
    compatible = abs(q["w"][a] - q["w"][b]).sum(1) * 0.5 < 0.22
    links = links[eligible[a] & eligible[b] & compatible]
    if not len(links):
        return w
    a, b = links.T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(w),) * 2)
    _, label = connected_components(graph, directed=False)
    live = np.unique(links)
    _, key, size = np.unique(label[live], return_inverse=True, return_counts=True)
    # A transitive chain can accidentally span a pleat or a slit.
    lo = np.full((len(size), 3), np.inf)
    hi = -lo
    np.maximum.at(hi, key, q["x"][live])
    np.minimum.at(lo, key, q["x"][live])
    ok = (size <= 12) & (length(hi - lo) <= 28.0)
    total = np.zeros((len(size), w.shape[1]))
    np.add.at(total, key, w[live])
    keep = ok[key]
    w[live[keep]] = (total / size[:, None])[key[keep]]
    return w


def knuckle_contact(names, q):
    """Carry the rim of a fingerless glove with the knuckle it covers."""
    body, tri = q["body"], q["t"]
    rig, parents = body["rigNames"], body["parents"]
    support = set(body["names"])
    free = q["free"] & (q["dist"] < 6.0)
    a, b, c = q["x"][tri].transpose(1, 0, 2)
    area = 0.5 * length(np.cross(b - a, c - a))
    amount = np.zeros(len(free))
    for palm, name in enumerate(rig):
        if not name.startswith("j_te_"):
            continue
        for root in np.flatnonzero(parents == palm):
            if rig[root] not in support:
                continue
            # A cap over the distal joint already has its own movement
            # support. Use area, so subdividing the glove cannot change
            # an open finger into a closed one.
            branch = {root}
            tip = set()
            for j in range(len(rig)):
                if parents[j] in branch:
                    branch.add(j)
                    if rig[j] in support:
                        tip.discard(parents[j])
                        tip.add(j)
            if not tip:
                continue
            covered = q["goal"][:, np.isin(names, rig[list(tip)])].sum(1)
            if area[((covered > 0.5) & free)[tri].sum(1) >= 2].sum() > 140.0:
                continue
            amount += q["goal"][:, np.isin(names, rig[list(branch)])].sum(1)
    return ramp((amount - 0.03) / 0.6) * ramp((9.0 - q["dist"]) / 6.0)


def sleeve_support(z, q, hosts):
    """Allocate each sleeve joint's support from its own moving arm."""
    if not hosts:
        return q
    w = q["w"]
    names = list(z["names"])
    # Keep detached decoration independent. On a fitted, joint-driven
    # sleeve the accessory's share belongs to its shoulder or arm.
    local = ramp((49.0 - q["dist"]) / 19.0) * ramp((q["chain"] + q["extra"] - 0.45) / 0.35)
    admitted = np.zeros(len(w))
    goal = q["goal"].copy()
    for host in sorted(set(hosts.values())):
        if host not in names or q["region"][names.index(host)] not in ("arml", "armr"):
            continue
        ix = np.flatnonzero([hosts.get(k) == host for k in names])
        load = w[:, ix].sum(1)
        if not load.any():
            continue
        j = names.index(host)
        # Use the host budget first. Preserve a majority share for a
        # hanging detail even when the nearest arm section has moved
        # from the shoulder to the forearm.
        shift = np.minimum(load, np.maximum(0.56 * load, goal[:, j]))
        budget = np.minimum(shift, goal[:, j])
        goal[:, j] -= budget
        goal *= (1.0 - (shift - budget) / (1.0 - budget).clip(1.e-7))[:, None]
        goal[:, ix] = w[:, ix] * (shift / load.clip(1.e-8))[:, None]
        admitted += load
    if admitted.any():
        arm = q["goal"][:, np.isin(q["region"], ("arml", "armr"))].sum(1)
        scale = local * ramp((arm - 0.5) / 0.35)
        goal = q["goal"] + scale[:, None] * (goal - q["goal"])
        # Protect contacts and permit a smooth transition back to
        # independent response as the material leaves the arm.
        extra = np.maximum(q["extra"] - admitted * scale, 0.)
        chain = np.minimum(q["chain"] + admitted * scale, 1.0)
        return dict(q, goal=goal, extra=extra, chain=chain, hosts=hosts)
    return q


def sleeve_root(q, weight, move):
    """Allow cloth spanning a rotating limb to keep its torso support."""
    region = q["region"]
    arm = np.isin(region, ("arml", "armr"))
    trunk = region == "upper"
    if not arm.any() or not trunk.any():
        return weight
    distal = weight[:, arm].sum(1)
    fixed = weight[:, trunk].sum(1)
    blend = ramp((fixed - .23) / .38) * ramp((.70 - distal) / .37)
    room = ramp((q["dist"] - 2.) / 9.) * ramp((49. - q["dist"]) / 17.)
    free = ramp((.32 - q["hanging"]) / .27) * ramp((.10 - q["extra"]) / .09)
    # A panel bridging the back of the arm root should roll over it
    # instead of following the full swing of the upper arm.
    pivot = (weight[:, arm] @ q["pivots"][arm]) / distal.clip(1.e-8)[:, None]
    toward = unit(pivot - q["x"])
    rear = ramp((toward[:, 2] - .05) / .37) * ramp((toward[:, 1] - .05) / .60)
    amount = .48 * move * free * room * blend * rear
    value = weight.copy()
    value[:, arm] *= (1. - amount[:, None])
    value[:, trunk] *= (1. + amount * distal / fixed.clip(1.e-8))[:, None]
    return value


def fitted_field(z, q, prior, move, report, upper=False):
    # Measure differential joint motion perpendicular to the supporting skin.
    # Sum descendant loads first so common movement cancels in the chain.
    names = list(z["names"])
    rig = list(q["body"]["rigNames"])
    if not rig:
        return prior
    parents = q["body"]["parents"]
    delta = q["goal"] - prior
    cols = {k: i for i, k in enumerate(rig)}
    loads = {}
    # A sleeve channel follows its native parent at bind. Count its
    # load there so rotating a common ancestor cancels exactly.
    for j, name in enumerate(names):
        carrier = name if name in cols else q.get("hosts", {}).get(name)
        if carrier in cols and np.any(delta[:, j]):
            i = cols[carrier]
            if i in loads:
                loads[i] += delta[:, j]
            else:
                loads[i] = delta[:, j].copy()
    x, normal = q["x"], q["normal"]
    projected = np.zeros(len(x))
    for i in range(len(rig) - 1, -1, -1):
        if i not in loads or parents[i] < 0:
            continue
        w = loads[i]
        parent = parents[i]
        if parent in loads:
            loads[parent] += w
        else:
            loads[parent] = w.copy()
        use = np.flatnonzero(abs(w) > 1.e-4)
        if len(use):
            r = x[use] - q["body"]["bind"][i, :3, 3]
            # Average squared normal excursion under a finite joint turn.
            lateral = length(np.cross(r, normal[use]))
            if upper:
                forward = dot(r, normal[use])
                projected[use] += w[use] ** 2 * (lateral ** 2 + (0.32 * forward) ** 2)
            else:
                projected[use] += (w[use] * lateral) ** 2
    # Infer mobility from the available normal gap. Absolute rotation of
    # the entire skeleton cancels, so a shared carrier never needs a change.
    rms = np.sqrt(projected)
    gap = np.maximum(q["gap"], 0.5)
    risk = ramp((rms - 0.12 * gap) / np.maximum(0.5 * gap, 1.5))
    near = ramp((50.0 - q["dist"]) / 28.0)
    support = ramp((q["chain"] - 0.30) / 0.40)
    free = ramp((0.32 - q["hanging"]) / 0.27) * ramp((0.10 - q["extra"]) / 0.09)
    if not upper:
        strength = 0.96 * move * free * near * support * risk
        report["articulatedSupport"] = int((strength > 0.1).sum())
        return prior + strength[:, None] * delta
    arm = q["goal"][:, np.isin(q["region"], ("arml", "armr"))].sum(1)
    extend = ramp((arm - 0.12) / 0.38) * ramp((rms - gap) / gap)
    support = np.maximum(support, ramp((q["chain"] - 0.2) / 0.35) * extend)
    near = np.maximum(near, ramp((65.0 - q["dist"]) / 35.0) * extend)
    # A small estimated swing calls for a fraction of the new support.
    pressure = ramp((rms - 0.45 * gap) / np.maximum(0.82 * gap, 1.1))
    # When the existing response and the local body frame are already
    # close, leave slack in suspended fabric. Arms turn much farther.
    turns = ramp((arm - 0.07) / 0.36)
    attached = ramp((10.0 - q["dist"]) / 8.0) * (1.0 - ramp(q["hanging"] / 0.15))
    reach = np.maximum(turns, attached)
    urgent = ramp((rms - 0.65 * gap) / np.maximum(1.05 * gap, 1.3))
    slack = reach + (1.0 - reach) * (0.05 + 0.95 * urgent)
    strength = (0.31 + 0.67 * pressure) * move * free * near * support * risk * slack
    report["articulatedSupport"] = int((strength > 0.1).sum())
    return prior + strength[:, None] * delta


def resolve(z, q, slot, report, source=None):
    x, t, w = q["x"], q["t"], q["w"]
    if slot == "_top" and np.any(q["extra"] > 0.0):
        q = sleeve_support(z, q, q["body"].get("equipmentParents", {}))
    move = q["free"] & (q["rigid"] < 0.01) & (q["extra"] < 0.1)
    ids = np.flatnonzero(move)
    if not len(ids) or not len(t):
        return z
    # A skirt hanging from the waistband already turns with the pelvis.
    prior = support(z, q, w, gain=0.40 if slot == "_dwn" else 0.56)
    if slot == "_dwn":
        prior = medial(z, q, prior)
    support_base = prior
    if slot in ("_top", "_dwn"):
        prior = fitted_field(z, q, prior, move, report, upper=slot == "_top")
    if slot == "_top":
        prior = sleeve_root(q, prior, move)
    sleeve = ramp((w[:, np.isin(q["region"], ["arml", "armr"])].sum(1) - 0.015) / 0.27)
    panel = ramp((q["hanging"] - 0.35) / 0.43)
    fitted = slot == "_dwn" and not np.any(q["hanging"] > 0.20)
    target = prior
    if fitted:
        size = np.full(len(x), 6.0)
    else:
        span = 36.0 if slot == "_top" else 19.0
        size = np.maximum(
            3.0, np.maximum(13.0 * sleeve, span * panel) * (0.45 + 0.55 * ramp(q["dist"] / 20.0))
        )
    if slot == "_dwn":
        # Put the change from pelvis to thigh into the slope solve too.
        # A hanging panel can share a slot with fitted shorts or a lining.
        # Only release the direct support where the cloth actually hangs.
        proximity = ramp((7.0 - q["dist"]) / 4.0)
        if not fitted:
            proximity *= ramp((0.20 - q["hanging"]) / 0.18)
        amount = proximity * ramp((q["chain"] - 0.75) / 0.18) * move
        target = prior + amount[:, None] * (q["goal"] - prior)
    if slot == "_glv":
        contact = knuckle_contact(z["names"], q) * move
        report["knuckleContact"] = int((contact > 0.1).sum())
        target = prior + contact[:, None] * (q["goal"] - prior)
    # Penalize a change in slope along the physical edges. A normal
    # gradient in support, e.g. down a sleeve, should cost nothing.
    A = tangent(x, t)
    H = A.T @ A
    contacts = 4.0 * stencil(x, t)
    K = diags(size**-2) + H + contacts
    used = np.any(target > 0.0, axis=0)
    rhs = -H[ids] @ target[:, used]
    factor = splu(K.tocsc()[ids][:, ids])
    inc = factor.solve(rhs)
    if slot == "_top" and contacts.nnz:
        # Contacts constrain the total change in support across layers.
        # Reuse the same factorization and taper out at independently
        # articulated sleeves, which can brush against the torso at rest.
        added = prior[:, used] - support_base[:, used]
        change = factor.solve(-contacts[ids] @ added)
        arm = np.isin(q["region"], ("arml", "armr"))
        reach = np.maximum(w[:, arm].sum(1), q["goal"][:, arm].sum(1))
        inc += (1.0 - ramp(reach[ids] / 0.08))[:, None] * change
    if not np.isfinite(inc).all():
        raise ValueError("Non-finite movement field")
    variation = abs(inc).sum(1) * 0.5
    limit = (
        0.012 + (0.45 if fitted else 0.10) * ramp(q["dist"][ids] / 16.0) + 0.015 * ramp(q["dist"][ids] / 50.0)
    )
    if fitted:
        # Permit more fairing only when the solve finds a steep change
        # inside the 3–7 mm transition. At either end the ordinary limit
        # and the original contact influence are unchanged.
        p = proximity[ids]
        transition = 4.0 * p * (1.0 - p) * ramp((variation - 0.03) / 0.08)
        limit += 0.08 * transition
        amount[ids] *= 1.0 - 0.5 * transition
    if slot == "_glv":
        limit += 0.08 * contact[ids]
    scale = np.minimum(1.0, limit / variation.clip(0.0001))
    new = (target if slot == "_glv" else prior).copy()
    new[np.ix_(ids, used)] += inc * scale[:, None]
    links = pairs(q)
    if slot == "_top":
        new += trunk_hold(z["names"], q)[:, None] * (w - new)
        anchored(z, q, source, new, report)
        new = shared_hang(q, new, move)
    if slot == "_dwn":
        # Restore direct AF contact without changing pins or rigid parts.
        new += amount[:, None] * (q["goal"] - new)
    new = coupled(w, new, links, move)
    if slot == "_dwn" and source is not None:
        from side_support import calf_ownership

        new = calf_ownership(z, q, source, new, move)
    out = z["w"][q["head"]].copy()
    out[move] = pack(new[move].clip(0.0, 1.0))
    report["gradientVertices"] = int(np.any(out != z["w"][q["head"]], axis=1).sum())
    return dict(z, w=out[q["alias"]])
