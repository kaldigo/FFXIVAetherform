"""Recover convex spans of a smooth fitted panel between clearance and AF cutting."""

import numpy as np


def select_panel(h, routes):
    # The support family is computed from the native garment. Arms, hems,
    # drapes, rigid ornaments and their own animation must remain independent.
    panel = (h["support"] == 0) & (h["kind"] != 1)
    for route in routes:
        if route["kind"] in ("rigid-shell", "seam-supported"):
            panel[route["faces"]] = False
    tri = h["uv"][h["t"]]
    panel &= abs(np.linalg.det(tri[:, 1:] - tri[:, :1])) > 1.e-12
    return panel


def arcs(q, pin, h, body, routes):
    from shell_fit import split_selected, unique, vd
    from unbend import dot, length, normal, unit
    from material_stencil import stencil

    x, t = q["x"], q["t"]
    parent = q["parent"][q["source"]]
    eligible = q["active"] & select_panel(h, routes)[parent]
    if not eligible.any():
        return q, None

    # One tangent plane per physical point. An edge can have two UV
    # charts, but all its copies must be split and lifted together.
    first, weld = unique(x.round(6))
    p, cells = x[first], weld[t]
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    base, owner = unique(np.sort(weld[edges], axis=1))
    i, j = weld[edges[base]].T
    chord = p[j] - p[i]
    span = length(chord)
    free = np.ones(len(p), bool)
    free[weld[q["sample"][pin][q["sw"][pin] > 1.e-8]]] = False
    if "slotVertex" in q:
        free[weld[q["slotVertex"]]] = False
    cut = (span > 11.) & (span < 55.) & free[i] & free[j] & (np.bincount(owner) == 2)
    cut[owner[~eligible.repeat(3)]] = False
    if not cut.any():
        return q, None

    tri = x[t]
    cross = normal(tri)
    face = unit(cross)
    a, b = np.roll(tri, -1, 1) - tri, np.roll(tri, 1, 1) - tri
    angle = np.arctan2(length(cross)[:, None], np.sum(a * b, axis=-1))
    sums = np.zeros_like(p)
    np.add.at(sums, cells, angle[:, :, None] * face[:, None])
    n = unit(sums)
    # Approximate the midpoint rise of a cubic with tangents projected
    # onto the two tangent planes. Ignore concavities and sharp folds.
    height = dot(n[j] - n[i], chord) / 8.
    cut &= (height > 0.20) & (dot(n[i], n[j]) > 0.20)
    smooth = np.sum(n[cells] * face[:, None], axis=-1).min(1) > 0.74
    # A convex run can border an intentional return (a collar, lip or
    # undercut). Do not change the diagonals in the end fan of that fold.
    turn = (8. * height) / np.maximum(span, 1.e-6)
    corners = np.zeros(len(p), bool)
    corners[cells[~smooth]] = True
    corner = (turn < -0.20) & (span > 4.)
    corners[i[corner]] = corners[j[corner]] = True
    cut &= ~corners[i] & ~corners[j]
    if not cut.any():
        return q, None

    ids = np.flatnonzero(cut)
    target = body["x"][body["t"]]
    mid = 0.5 * (p[i[ids]] + p[j[ids]])
    dist, _, _, _, axis, gap = vd.surface(mid, target, vd.normals(target))
    direction = unit(n[i] + n[j])
    cut[ids] &= (gap > -15.) & (dist < 16.) & (dot(direction[ids], axis) > 0.68)
    if not cut.any():
        return q, None

    # Do not lift a backing into its trim, or break a paired diagonal.
    paired = np.zeros(len(t), bool)
    paired[q["active"]] = stencil(p, cells[q["active"]], 2.5, protect=True)
    cut[owner[paired.repeat(3)]] = False
    if not cut.any():
        return q, None

    take = cut[owner]
    order = unique(np.sort(edges[take], axis=1))[0]
    idx = owner[take][order]
    out = split_selected(q, edges, owner, cut)
    out["x"][len(x):] += np.minimum(height[idx], 2.35)[:, None] * direction[idx]
    panel = np.zeros(len(h["t"]), bool)
    # Restrict the shading pass to this fan and its immediate neighbours.
    # A single curved edge must not change a separate flat panel.
    incident = np.zeros(len(p), bool)
    incident[cells[take.reshape(-1, 3).any(1)]] = True
    nearby = incident[cells].any(1)
    panel[parent[nearby & eligible & smooth & ~paired]] = True
    return out, panel
