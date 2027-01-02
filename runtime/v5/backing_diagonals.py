import numpy as np
from shell_fit import unique
from unbend import length
from unbend import normal
from unbend import unit
from unbend import dot
from fit import pack


def diagonal_pairs(z, allowed):
    """Pairs of oriented quads with exactly the same four physical corners."""
    x = z["x"]
    t = z["t"]
    if not allowed.any():
        return
    point, alias = unique(x.round(6))
    # A real gap, a rigid detail, a hidden draw or a conflicting response
    # on a welded corner disqualifies a diagonal. Do not move sample edges.
    cells = alias[t]
    edges = cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, rev = unique(np.sort(edges, axis=1))
    rows = np.argsort(rev, kind="stable")
    rows = rows[np.bincount(rev)[rev[rows]] == 2].reshape(-1, 2)
    rows = rows[np.all(allowed[rows // 3], axis=1)]
    rows = rows[np.all(edges[rows[:, 0]] == edges[rows[:, 1], ::-1], axis=1)]
    if not len(rows):
        return
    diagonals = edges[rows[:, 0]]
    corners = np.c_[diagonals, cells[rows // 3, (rows + 2) % 3]]
    key = np.sort(corners, axis=1)
    # At a free perimeter, the two users of an edge may be a front
    # and a back. Reject those *before* grouping by the four corners.
    n = unit(normal(x[t]))
    keep = (np.diff(key, axis=1) > 0).all(1)
    keep &= dot(n[rows[:, 0] // 3], n[rows[:, 1] // 3]) > 0.94
    key = key[keep]
    rows = rows[keep]
    diagonals = diagonals[keep]
    if not len(rows):
        return
    _, candidate = unique(key)
    order = np.argsort(candidate, kind="stable")
    a, b = order[np.bincount(candidate)[candidate[order]] == 2].reshape(-1, 2).T
    if not len(a):
        return
    d1, d2 = diagonals[a], diagonals[b]
    faces = np.c_[rows[a] // 3, rows[b] // 3]
    # Ensure unique, disjoint diagonals and no ambiguous fans.
    quad = np.c_[d1, d2]
    valid = (np.diff(np.sort(quad, axis=1), axis=1) > 0).all(1)
    valid &= (np.bincount(faces.ravel())[faces] == 1).all(1)
    # Confirm that each occurrence of a shared point carries one weight.
    valid &= (z["w"][t[faces]] == z["w"][point[cells[faces]]]).all((1, 2, 3))
    valid &= dot(n[faces[:, 0]], n[faces[:, 2]]) < -0.94
    # Closest points of the two diagonals. Retain independent UVs at
    # these two addresses even though the new position is common.
    A, C, B, D = x[point[quad]].transpose(1, 0, 2)
    u = C - A
    v = D - B
    d = A - B
    l = dot(u, u)
    r = dot(v, v)
    f = dot(u, v)
    det = l * r - f * f
    s = (f * dot(v, d) - dot(u, d) * r) / det.clip(1.0e-9)
    h = (dot(v, d) * l - f * dot(u, d)) / det.clip(1.0e-9)
    first = A + u * s[:, None]
    second = B + v * h[:, None]
    valid &= (det > 0.08 * l * r) & (np.minimum(s, h) > 0.12) & (np.maximum(s, h) < 0.88)
    if not valid.any():
        return
    return dict(
        faces=faces[valid],
        points=point[quad[valid]],
        at=(first + second)[valid] * 0.5,
        gap=length(first - second)[valid],
        fractions=np.c_[s, h][valid],
        rows=np.c_[rows[a], rows[b]][valid],
    )


def conform(z, allowed, body, bn):
    """Fan each side around one physical point without crossing either UV edge."""
    from shell_fit import vd

    pair = diagonal_pairs(z, allowed)
    if pair is None:
        return z
    q = pair["points"]
    x = z["x"]
    t = z["t"]
    # Only reconcile incidental twist of a shared sheet, never a gap
    # between two layers. Preserve any registered interpolation cell.
    diag = length(x[q[:, ::2]] - x[q[:, 1::2]])
    valid = (diag.min(1) > 55.0) & (pair["gap"] <= 1.0)
    pin = np.r_[z.get("skinPins", np.empty(0, int)), z.get("slotPins", np.empty(0, int))]
    locked = np.r_[
        z["sample"][pin][z["sw"][pin] > 1.0e-8], z["sample"][(z["sw"] > 1.0e-8).sum(1) > 1].ravel()
    ]
    if len(locked):
        _, alias = unique(x.round(6))
        valid &= ~np.isin(alias[q], alias[locked]).any(1)
    if not valid.any():
        return z
    dist, _, _, _, _, gap = vd.surface(pair["at"], body, bn)
    valid &= (gap > 8.0) & (dist < 220.0)
    if not valid.any():
        return z
    # The first occurrence of each diagonal runs forwards and its
    # neighbour backwards. Each UV seam still gets its own vertex.
    f = pair["fractions"][valid]
    fraction = np.stack([f, 1.0 - f], axis=-1).reshape(-1)
    rows = pair["rows"][valid].ravel()
    faces = rows // 3
    a, b, c = t[faces[:, None], (rows[:, None] + np.arange(3)) % 3].T
    index, alias = unique(np.sort(np.c_[a, b], axis=1))
    m = alias + len(x)
    other = t.copy()
    other[faces] = np.c_[a, m, c]
    source = np.r_[np.arange(len(t)), faces]
    out = dict(
        z,
        t=np.vstack([other, np.c_[m, b, c]]),
        **{key: z[key][source] for key in ("typ", "source", "active")},
    )
    out["x"] = np.vstack([x, pair["at"][valid][index // 4]])
    if "waistDelta" in z:
        # As with the physical crossing, one address shared by both diagonals.
        d = z["waistDelta"]
        m = (1.0 - f[:, :, None]) * d[q[valid, ::2]] + f[:, :, None] * d[q[valid, 1::2]]
        out["waistDelta"] = np.vstack((d, m.mean(1)[index // 4]))
    for key in ("uv", "clearanceOffset", "sourceSurface", "outerSupport"):
        if key in z:
            src = z[key]
            up = fraction[index]
            if src.ndim == 2:
                up = up[:, None]
            out[key] = np.concatenate([src, src[a[index]] * (1.0 - up) + src[b[index]] * up])
    w = z["w"]
    common = ((1.0 - f[:, :, None]) * w[q[valid, ::2]] + f[:, :, None] * w[q[valid, 1::2]]).mean(1)
    out["w"] = np.vstack([w, pack(common)[index // 4]])
    return out
