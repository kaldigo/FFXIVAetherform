import numpy as np
import v4_deformation as vd


def sampled(M, x, body, prior):
    # The skin can run through a closure even with all its vertices
    # outside. Test its actual authored material addresses. Keep normal
    # clearance for short edges, shallow dips, and anything new in AF.
    span = (M @ np.square(x) - np.square(M @ x)).sum(1)
    idx = np.flatnonzero(span > 30.0**2)
    if not len(idx):
        return prior
    point = M[idx] @ x
    d, _, _, _, _, gap = vd.surface(point, body, vd.normals(body))
    confident = (gap < -8.0) & (d > 8.0)
    k = idx[confident]
    reserve = prior.copy()
    reserve[k] = np.minimum(reserve[k], gap[confident] * np.clip((-gap[confident] - 8.0) / 10.0, 0.0, 1.0))
    return reserve


def waist_closure(r, h, stock):
    """Find the authored underside spanning an otherwise single waist sheet."""
    if "island" not in h or stock is None:
        return
    core = np.isin(r["names"], ("j_kosi", "j_sebo_a"))
    if not core.any():
        return
    t = r["t"]
    strength = r["w"][:, core].sum(1)
    ids = np.flatnonzero(r["active"] & (strength[t].mean(1) > 0.5))
    if not len(ids):
        return
    # Follow native faces through subdivision. Probing each little triangle
    # separately loses the span and stock penetration of a closing panel.
    xyz = r["x"][t[ids]]
    normals = vd.normals(xyz)
    wide = np.square(xyz - np.roll(xyz, 1, axis=1)).sum(2).max(1) > 60.0**2
    down = wide & (normals[:, 1] < -0.8)
    if not down.any():
        return
    ids = ids[down]
    _, _, _, _, ns, gap = vd.surface(xyz[down].mean(1), stock, vd.normals(stock))
    across = abs((normals[down] * ns).sum(1)) < 0.5
    inner = ids[across & (gap < -8.0)]
    if not len(inner):
        return
    corners = np.unique(t[inner])
    owners = np.unique(h["island"][corners])
    if len(owners) != 1:
        return
    points = r["x"][corners]
    half = abs(points[:, 0]).max()
    if not (points[:, 0].min() < -0.7 * half and points[:, 0].max() > 0.7 * half):
        return

    # Do not infer the clearance of another hip layer from this one.
    waist = [k.startswith(("j_kosi", "j_sebo_a", "j_sk_", "j_asi_a")) for k in r["names"]]
    strength = r["w"][:, waist].sum(1)
    same = h["island"][t[:, 0]] == owners[0]
    other = r["x"][t[r["active"] & ~same & (strength[t].mean(1) > 0.5)]]
    if len(other):
        dy = other[:, :, 1] - np.median(points[:, 1])
        flank = abs(other[:, :, 0]).max(1) > 0.7 * half
        if (flank & (dy.min(1) < 0.5 * half) & (dy.max(1) > -0.5 * half)).any():
            return
    # Include the next triangle of the same closing panel up to the rim.
    def edges(faces):
        pair = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2).astype(np.int64)
        return pair[:, :, 0] * len(r["x"]) + pair[:, :, 1]

    adjacent = np.isin(edges(t[ids]), edges(t[inner])).any(1)
    return ids[across & adjacent & same[ids]]


def interior_samples(q, t, M, closure):
    """Only samples owned exclusively by the underside can lose pressure."""
    from scipy.sparse import coo_matrix

    parent = q["parent"][q["source"][q["active"]]]
    inner = np.isin(parent, closure)
    vertices = np.zeros(M.shape[1])
    vertices[t[inner]] = 1.0
    rows = np.flatnonzero(M @ vertices > 1.0 - 1.0e-8)
    result = np.zeros(M.shape[0], bool)
    if len(rows):
        # A row lies on a face if all its nonzero barycentric weights
        # lie on that face. An edge or vertex shared with cloth stays live.
        incidence = coo_matrix(
            (np.ones(t.size), (t.ravel(), np.arange(len(t)).repeat(3))),
            shape=(M.shape[1], len(t)),
        ).tocsr()
        incidence.data[:] = 1.0
        probe, face = ((M[rows] @ incidence) > 1.0 - 1.0e-8).nonzero()
        result[rows[probe[inner[face]]]] = True
        result[rows[probe[~inner[face]]]] = False
    return result


def relief(x, probe, inside, links, depth, gap, margin, radius, reach, body):
    """Fade out the contribution of a buried closure inside its own waist."""
    from free_response import ramp
    from scipy.spatial import cKDTree

    panel = probe[inside]
    half = abs(panel[:, 0]).max()
    if half < 1.0 or radius <= 0.0:
        return
    # Use the dimensions of the fitted waist. Do not let tiny influences
    # through the shared stiffness matrix perturb a distant sleeve or hem.
    waist = np.median(panel[:, 1])
    dy = abs(x[:, 1] - waist)
    vertical = np.clip((1.1 * half - dy) / (0.7 * half), 0.0, 1.0)
    lateral = np.clip((2.2 * half - abs(x[:, 0])) / (0.6 * half), 0.0, 1.0)
    weight = ramp(vertical * lateral)
    # The thighs swing up under the front. Keep the ordinary response
    # there and below the two leg pivots, even when clear at rest.
    if "bind" not in body or "rigNames" not in body:
        return
    legs = np.isin(body["rigNames"], ("j_asi_a_l", "j_asi_a_r"))
    if legs.sum() != 2:
        return
    hip = body["bind"][legs, :3, 3].mean(0)
    span = waist - hip[1]
    if span <= 1.0:
        return
    pivots = abs(body["bind"][legs, 0, 3]).mean()
    if pivots < 1.0:
        return
    # Inside the leg pivots the closure also supports the overlapping
    # back panels. Only unload the free flanks, tapering towards both
    # ends of the fold. Keep a small share of the load at the widest
    # point so the side doesn't turn back in at the rim.
    dz = x[:, 2] - hip[2]
    above = ramp((x[:, 1] - hip[1]) / (0.92 * span))
    flank = ramp((abs(x[:, 0]) - pivots) / (0.25 * half))
    weight *= ramp(1.0 - dz / (0.4 * half)) * above
    weight *= flank * ramp(1.0 + dz / (0.5 * half)) * 0.90
    # True pressure on the outer fabric, including any shared rim,
    # needs its full support. Keep this boundary fixed for all iterations.
    outer = ~inside & (depth < reach) & (gap < 2.0 * margin)
    if outer.any():
        distance = cKDTree(probe[outer]).query(x)[0]
        weight *= ramp(distance / radius - 0.5)
    # Both sides of a material link must retain their normal response.
    # A small change in their gap can trigger a different layer repair.
    if len(links):
        distance = cKDTree(links).query(x)[0]
        weight *= ramp(distance / radius)
    return weight[:, None] if weight.any() else None


def retains_clearance(M, inside, body, normals, target, ordinary, trial):
    """Accept only if all affected exterior probes retain their required room."""
    if not np.isfinite(trial).all():
        return False
    moved = np.any(abs(trial - ordinary) > 1.0e-7, axis=1)
    rows = np.flatnonzero(~inside & (M @ moved > 0.0))
    if not len(rows):
        return True
    new = vd.surface(M[rows] @ trial, body, normals)[-1]
    if not np.isfinite(new).all():
        return False
    close = new < target[rows] - 0.001
    if not close.any():
        return True
    old = vd.surface(M[rows[close]] @ ordinary, body, normals)[-1]
    return bool((new[close] >= old - 0.001).all())
