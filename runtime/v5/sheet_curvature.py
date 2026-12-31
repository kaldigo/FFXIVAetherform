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
        amount *= 1.0 - 0.8 * ramp(np.asarray((lower - 0.05) / 0.35))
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


def resolve(z, q, slot, report, source=None):
    x, t, w = q["x"], q["t"], q["w"]
    move = q["free"] & (q["rigid"] < 0.01) & (q["extra"] < 0.1)
    ids = np.flatnonzero(move)
    if not len(ids) or not len(t):
        return z
    # A skirt hanging from the waistband already turns with the pelvis.
    prior = support(z, q, w, gain=0.40 if slot == "_dwn" else 0.56)
    if slot == "_dwn":
        prior = medial(z, q, prior)
    sleeve = ramp((w[:, np.isin(q["region"], ["arml", "armr"])].sum(1) - 0.015) / 0.27)
    panel = ramp((q["hanging"] - 0.35) / 0.43)
    fitted = slot == "_dwn" and not np.any(q["hanging"] > 0.20)
    target = prior
    if fitted:
        size = np.full(len(x), 6.0)
        # Let the slope solve see the same change of support as the
        # exported cloth. A blend added only after solving can fold a
        # short face where the skin switches from pelvis to thigh.
        proximity = ramp((7.0 - q["dist"]) / 4.0)
        amount = proximity * ramp((q["chain"] - 0.75) / 0.18) * move
        target = prior + amount[:, None] * (q["goal"] - prior)
    else:
        span = 36.0 if slot == "_top" else 19.0
        size = np.maximum(
            3.0, np.maximum(13.0 * sleeve, span * panel) * (0.45 + 0.55 * ramp(q["dist"] / 20.0))
        )
    if slot == "_glv":
        contact = knuckle_contact(z["names"], q) * move
        report["knuckleContact"] = int((contact > 0.1).sum())
        target = prior + contact[:, None] * (q["goal"] - prior)
    # Penalize a change in slope along the physical edges. A normal
    # gradient in support, e.g. down a sleeve, should cost nothing.
    A = tangent(x, t)
    H = A.T @ A
    K = diags(size**-2) + H + 4.0 * stencil(x, t)
    used = np.any(target > 0.0, axis=0)
    inc = splu(K.tocsc()[ids][:, ids]).solve(-H[ids] @ target[:, used])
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
    if fitted:
        # Restore direct AF contact without changing pins or rigid parts.
        new += amount[:, None] * (q["goal"] - new)
    new = coupled(w, new, links, move)
    out = z["w"][q["head"]].copy()
    out[move] = pack(new[move].clip(0.0, 1.0))
    report["gradientVertices"] = int(np.any(out != z["w"][q["head"]], axis=1).sum())
    return dict(z, w=out[q["alias"]])
