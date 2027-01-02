"""Local pressure on a material chart with a stable, unrelieved carrier.

The main solve uses the original pressure coordinates for welding, contact
ordering, cut addresses, taper and movement. waistDelta is the second load
from that same factorization. It follows the same construction operations,
including chart edges, and has its own constraints on the affected cells.
"""

import numpy as np


MIN_SIDE_GAIN = 0.5  # mm of mean improvement on the outside of the garment


def connected_shift(t, shift, closure, *, through=None):
    """Stop the influence at empty space and the edge of its material patch."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    live = np.any(shift != 0.0, axis=1)
    if through is not None:
        live[t[through]] = True
    seed = np.unique(t[closure])
    live[seed] = True
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = edges[live[edges].all(1)]
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(live),) * 2)
    _, label = connected_components(graph, directed=False)
    return np.where(np.isin(label, label[seed])[:, None], shift, 0.0)


def blend_load(t, points, delta):
    """Diffuse only the pressure change on its connected patch, with fixed borders."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    active = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1.e-5)
    if not len(active):
        return delta
    a, b = t.ravel(), np.roll(t, 1, axis=1).ravel()
    span = np.linalg.norm(points[a] - points[b], axis=1)
    # Beyond one ordinary pressure cell, a long triangle should not carry
    # a sharp correction to an unrelated part of the drape.
    w = np.exp(-np.square(span / 30.0)) / np.maximum(1., span)
    edges = coo_matrix((w, (a, b)), shape=(len(points),) * 2).tocsr()
    edges = (edges + edges.T) * 0.5
    system = diags(1. + 5. * np.asarray(edges.sum(1)).ravel()) - 5. * edges
    result = delta.copy()
    result[active] = splu(system[active][:, active].tocsc()).solve(delta[active])
    return result


def side_gain(reference, ordinary, relaxed, body):
    """Compare both flanks at matching heights about this rig's waist."""
    if "bind" not in body or "rigNames" not in body:
        return 0.0
    joints = dict(zip(body["rigNames"], body["bind"][:, :3, 3]))
    if not all(k in joints for k in ("j_kosi", "j_asi_a_l", "j_asi_a_r")):
        return 0.0
    center, level = joints["j_kosi"][:2]
    hip = (joints["j_asi_a_l"] + joints["j_asi_a_r"]) * 0.5
    span = level - hip[1]
    if span <= 1.0:
        return 0.0
    # Use the same reference band for all three surfaces. A narrowing at
    # a buried triangle, or a change to a loose sleeve, is not a hip gain.
    height = level + span * np.linspace(-0.35, 0.46, 48)
    region = np.max(abs(ordinary[:, :, 0] - center), axis=1) < 2.1 * span
    if not region.any():
        return 0.0

    def sides(triangles):
        a = triangles[:, :, :2]
        touch = (a[:, :, 1].max(1) > height[0]) & (a[:, :, 1].min(1) <= height[-1])
        a = a[touch]
        b = a[:, [1, 2, 0]]
        start = a.reshape(-1, 2)
        end = b.reshape(-1, 2)
        edge = end - start
        low = np.minimum(start[:, 1], end[:, 1])
        high = np.maximum(start[:, 1], end[:, 1])
        profile = np.full((len(height), 2), np.nan)
        for i, y in enumerate(height):
            hit = (low <= y) & (y < high)
            if hit.any():
                x = start[hit, 0] - center + edge[hit, 0] * (y - start[hit, 1]) / edge[hit, 1]
                if x.min() < 0.0 < x.max():
                    profile[i] = -x.min(), x.max()
        return profile

    before = sides(reference[np.max(abs(reference[:, :, 0] - center), axis=1) < 2.1 * span])
    old = sides(ordinary[region])
    new = sides(relaxed[region])
    gain = abs(old - before) - abs(new - before)
    valid = np.isfinite(gain)
    return float(gain[valid].mean()) if valid.any() else 0.0


def contacts(x, t, body, affected):
    """Only compare interactions with this patch, in the whole dressed model."""
    import scoring

    diagnostic = {}
    scoring.measure(x[t], body, 0.5, diagnostic=diagnostic)
    raw = diagnostic["contacts"]
    cloth = raw[raw[:, 1] < len(t)]
    a, b = cloth[:, :2].astype(int).T
    take = affected[a] | affected[b]
    lengths = dict(zip(zip(a[take], b[take]), cloth[take, 2]))
    # A buried return is allowed to stay buried. Compare the exposed
    # patches by cloth triangle and camera, not total body intersections.
    pixels = {}
    for view in diagnostic["patches"]:
        faces = view[:, 4].astype(int)
        ids, counts = np.unique(faces[affected[faces]], return_counts=True)
        pixels.update({(int(view[0, 1]), i): n for i, n in zip(ids, counts)})
    return lengths, pixels


def limit_motion(x, w, t, alias, delta):
    """Leave room to flex at a joint, without modifying the motion weights."""
    # Across a long or narrow triangle a small tip movement can rotate
    # the cloth a long way. Estimate how much of the bone distribution
    # can change over one span, using only this cell's material supports.
    faces = t[np.any(delta[alias[t]] != 0.0, axis=(1, 2))]
    if not len(faces):
        return
    p = x[faces]
    span = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2).max(1)
    weights = w[faces].astype(float) / 255.0
    gradient = np.linalg.pinv(p[:, 1:] - p[:, :1]) @ (weights[:, 1:] - weights[:, :1])
    change = 0.5 * span * np.linalg.norm(gradient, axis=1).sum(1)
    # A broad return spanning an entire transfer also holds the sides
    # apart as the torso bends. Keep its original load through the shared
    # underside, including stationary centre corners. Nearby independent
    # panels still qualify for relief. Use the same span and facing as
    # the source classification, measured on the actual emitted cells.
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    down = cross[:, 1] < -0.8 * np.linalg.norm(cross, axis=1)
    structural = down & (span > 60.0) & (change >= 1.0)
    if structural.any():
        delta -= connected_shift(alias[faces], delta, structural, through=down)
    # Bound the extrapolation on skinny inlay cells by twice the actual
    # weight difference. Fade only in the last quarter of a full transfer.
    spread = np.max(np.abs(weights - np.roll(weights, 1, axis=1)).sum(2), axis=1)
    blend = (4.0 * np.minimum(change, spread) - 3.0).clip(0.0, 1.0)
    cap = np.ones(len(delta))
    np.minimum.at(cap, alias[faces], (1.0 - blend * blend * (3.0 - 2.0 * blend))[:, None])
    delta *= cap[:, None]


def adjacent(t):
    """Manifold neighbours, including UV cuts, in the same material order."""
    a = t.ravel()
    b = t[:, [1, 2, 0]].ravel()
    keys = np.minimum(a, b).astype(np.int64) * (int(t.max()) + 1) + np.maximum(a, b)
    order = np.argsort(keys)
    _, index, count = np.unique(keys[order], return_index=True, return_counts=True)
    start = index[count == 2]
    u, v = order[start], order[start + 1]
    pair = (a[u] == b[v]) & (a[u] != b[u])
    return u[pair] // 3, v[pair] // 3


def crease_guard(x, t, affected):
    from unbend import normal, dot, unit

    a, b = adjacent(t)
    on = affected[a] | affected[b]
    a, b = a[on], b[on]

    def angle(points):
        normals = unit(normal(points[t]))
        return np.arccos(dot(normals[a], normals[b]).clip(-1.0, 1.0))

    old = angle(x)

    def reject(points):
        # A large turn on one face can be an intentional change of slope.
        # Test the actual bend shared by the two faces at rest as well.
        sharp = angle(points) > old + np.pi / 4.0
        return t[np.r_[a[sharp], b[sharp]]].ravel()

    return reject


def constrain(z, ref, pin, body, *, motion=False):
    """Back off a conflicting load only along its own welded material."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from independent_repairs import material_pairs
    from unbend import matrices, normal, dot, length
    from material_policy import reversals

    locks = np.union1d(pin, z.get("slotPins", np.empty(0, int)))
    F, x, cells, directions, area, _, _, fixed, alias = matrices(z, ref, locks)
    n = len(x)
    t = z["t"][z["active"]]
    # All copies of a UV seam share a displacement. Keep the source
    # addresses of sewn corners, including nontrivial barycentric samples.
    delta = np.zeros_like(x)
    np.add.at(delta, alias, z["waistDelta"])
    delta /= np.bincount(alias)[:, None]
    delta[fixed] = 0.0
    if motion:
        limit_motion(z["x"], z["w"], t, alias, delta)
    before = F @ x
    left, right = material_pairs(ref)
    if len(left):
        d = F[n:] @ delta
        split = length(d[left] - d[right]) > 1.e-7
        if split.any():
            delta[F[n + np.r_[left[split], right[split]]].indices] = 0.0
    live = np.any(delta != 0, axis=1)
    if not live.any():
        return delta[alias], 0

    # Connect incident samples and their real parent triangles. Stop at
    # fixed borders, even on a jacket with one continuous UV island.
    moved = F @ live > 0
    affected = live[alias[t]].any(1)
    tested = moved[cells].any(1) & np.r_[z["active"], ref["active"]]
    rows = cells[tested]
    incident = F[rows.ravel()].tocoo()
    graph = coo_matrix((np.ones(incident.nnz), (incident.row // 3, incident.col)),
                       shape=(len(rows), n)).tocsr()
    graph = graph.multiply(live).tocsr()
    graph.eliminate_zeros()
    _, group = connected_components(graph.T @ graph, directed=False)
    rest = normal(before[rows])
    magnitude = length(rest)
    check_bend = crease_guard(x, alias[t], affected)
    threshold = np.cos(np.pi / 4.0)
    floor = np.minimum(area[tested], 0.25 * area[tested])
    old_gap = length(before[n + left] - before[n + right])
    old_reverse = reversals(before[n:], ref)
    skin = body["x"][body["t"]]
    ordinary = None
    for attempt in range(9):
        posed = before + F @ delta
        normals = normal(posed[rows])
        # Bound turns on both the actual triangles and the corresponding
        # source triangles. A valid winding alone can hide a sharp crease.
        bent = dot(normals, rest) < threshold * length(normals) * magnitude
        flipped = dot(normals, directions[tested]) < floor - 1.e-9
        reject = graph[(bent & (magnitude > 0.01)) | flipped].indices
        reject = np.r_[reject, check_bend(posed[:n])]
        gap = length(posed[n + left] - posed[n + right])
        split = gap > old_gap + 1.e-6
        if split.any():
            reject = np.r_[reject, F[n + np.r_[left[split], right[split]]].indices]
        reverse = reversals(posed[n:], ref) & ~old_reverse
        if reverse.any():
            from early_sheet import linked_faces

            linked = ref["t"][linked_faces(ref, reverse)]
            reject = np.r_[reject, F[n + linked.ravel()].indices]
        if not len(reject):
            if ordinary is None:
                ordinary = contacts(z["x"], t, skin, affected)
            lengths, pixels = contacts(z["x"] + delta[alias], t, skin, affected)
            bad = [k for pair, v in lengths.items() if v > ordinary[0].get(pair, 0) + 0.001 for k in pair]
            bad.extend(k for (view, k), v in pixels.items() if v > ordinary[1].get((view, k), 0))
            if not bad:
                return delta[alias], attempt
            reject = alias[t[bad]].ravel()
        conflict = np.isin(group, group[reject[live[reject]]])
        delta[conflict] *= 0.5 if attempt < 7 else 0.0
        if not delta.any():
            return delta[alias], attempt + 1
    return np.zeros_like(z["x"]), 9


def finish(z, ref, pin, body, order):
    delta, retries = constrain(z, ref, pin, body)
    order["waistPanel"] = dict(gain=float(z["waistGain"]), retries=retries,
                               peak=float(np.linalg.norm(delta, axis=1).max(initial=0.0)))
    result = dict(z)
    result.pop("waistGain")
    if delta.any():
        result.update(x=z["x"] + delta, waistControl=z["x"], waistDelta=delta)
    else:
        result.pop("waistDelta")
    return result


def restore(z, folder, body, order):
    """Check motion on the final cuts and synthesized weights."""
    with np.load(folder / "reference.npz") as ref:
        delta, retries = constrain(z, ref, z["skinPins"], body, motion=True)
    order["waistPanel"].update(motionRetries=retries, finalPeak=float(np.linalg.norm(delta, axis=1).max()))
    result = dict(z, x=z["x"] + delta)
    result.pop("waistDelta")
    # The panel normal smoother can span the torso. Keep just the original
    # positions needed to hold its boundary, also on a movement cache hit.
    edited = np.flatnonzero((result["x"] != z["x"]).any(1))
    if len(edited):
        result.update(shadeIds=edited, shadePositions=z["x"][edited])
    return result
