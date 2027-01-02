"""Rebuild fitted cloth shading without turning UV splits into creases."""

import numpy as np
from scipy.spatial import cKDTree


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-15)


def _smooth_short_edges(x, t, n, authored, normal, combine):
    # Short edges from the clearance cuts can leave a sharp highlight
    # across an originally smooth panel. Estimate the shading over one
    # local fan, treating source creases and folds as boundaries.
    a, b = t.ravel(), np.roll(t, -1, axis=1).ravel()
    source = np.sum(authored[a] * authored[b], axis=1)
    sharp = source < 0.90
    hold = np.zeros(len(x), bool)
    hold[a[sharp]] = hold[b[sharp]] = True
    # Leave a safety margin on faces already close to grazing incidence.
    hold[a[np.sum(n[t] * normal[:, None], axis=2).ravel() < 0.15]] = True
    allowed = (combine(np.bincount(a, minlength=len(x))) >= 3) & ~combine(hold)
    dist2 = np.sum((x[a] - x[b]) ** 2, axis=1)
    aligned = np.sum(n[a] * n[b], axis=1)
    use = (allowed[a] | allowed[b]) & (dist2 < 100.) & (source > 0.99)
    use &= (aligned > 0.6) & (source - aligned > 0.004)
    if not use.any():
        return n
    a, b = a[use], b[use]
    weight = (1. - dist2[use] / 100.) ** 2 * (source[use] - 0.99) * 100.
    change = (n[b] - n[a]) * weight[:, None]
    delta = np.zeros_like(n)
    np.add.at(delta, a, change)
    np.add.at(delta, b, -change)
    total = np.bincount(np.r_[a, b], np.tile(weight, 2), minlength=len(x))
    delta = combine(delta) / np.maximum(2., combine(total))[:, None]
    delta[~allowed] = 0.
    # Bound the rotation to about eight degrees on a sparse fan.
    return unit(n + 0.45 * delta / np.maximum(1., 3.5 * np.linalg.norm(delta, axis=1, keepdims=True)))


def _panel_normals(x, t, reference, n, fallback, face, panel, i, j, attached):
    """Estimate shading on the same smooth patch, independent of cut density."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    # Reuse the exact UV seam equivalences from normals(). No proximity links to
    # nearby linings, opposing charts or discontinuous source normals.
    welded = np.arange(len(x))
    if len(i):
        from scipy.sparse.csgraph import connected_components

        seam = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(x), len(x)))
        _, labels = connected_components(seam, directed=False)
        welded = np.unique(labels, return_index=True)[1][labels]
    ids, rev = np.unique(welded[t[panel]], return_inverse=True)
    cells = rev.reshape(-1, 3)
    a, b, c = (np.roll(cells, k, axis=1).ravel() for k in (0, -1, 1))
    p = x[ids]
    e, f = p[a] - p[c], p[b] - p[c]
    area = np.linalg.norm(np.cross(e, f), axis=1)
    mass = np.bincount(a, weights=area / 6., minlength=len(p)).clip(min=0.05)
    # A cotangent stencil replaces a fixed number of smoothing steps.
    # A sliver cannot dominate a broad panel or create a negative weight.
    cot = 0.5 * np.sum(e * f, axis=1) / np.maximum(area, 1.e-8)
    edges = coo_matrix((cot, (a, b)), shape=(len(p), len(p))).tocsr()
    edges = (edges + edges.T).tocoo()
    v = n[ids]
    src = reference[ids]
    a, b = edges.row, edges.col
    align = np.sum(v[a] * v[b], axis=1)
    smooth = np.sum(src[a] * src[b], axis=1)
    w = edges.data.clip(0., 12.) * np.clip((align - 0.34) / 0.35, 0., 1.)
    w *= np.clip((smooth - 0.77) / 0.16, 0., 1.)
    graph = coo_matrix((w, (a, b)), shape=edges.shape).tocsc()
    radius = 10.
    system = diags(mass + radius**2 * np.asarray(graph.sum(1)).ravel(), format="csc") - radius**2 * graph
    # Retain the broad highlight and the curvature of the authored panel.
    base = 0.6 * src
    fit = unit(base + splu(system).solve(mass[:, None] * (v - base)))
    # Ease out at the edge of an eligible patch. Keep grazing faces,
    # hard creases and the backs of double-sided draws unchanged.
    count = np.bincount(welded[t].ravel(), minlength=len(x))[ids]
    weight = np.bincount(cells.ravel(), minlength=len(ids)) / count
    hold = np.sum(n[t] * face[:, None], axis=2) < 0.24
    locked = np.zeros(len(x), bool)
    locked[welded[t[hold]]] = True
    weight[locked[ids] | (np.sum(src * v, axis=1) < 0.40)] = 0.
    delta = fit - v
    size = np.linalg.norm(delta, axis=1)
    # Short clearance cuts anchored to skin can turn one side of a
    # smooth fan by more than the usual limit. Relax that bound locally,
    # retaining the same authored-normal, crease and grazing checks.
    limit = 0.205
    if attached is not None:
        limit = np.where(np.isin(ids, welded[t[attached]]), 0.35, limit)
    gain = weight / np.maximum(1., size / limit)
    result = fallback.copy()
    result[ids] = unit(fallback[ids] + gain[:, None] * (fit - fallback[ids]))
    affected = np.zeros(len(x), bool)
    affected[ids] = True
    out = fallback.copy()
    selected = affected[welded]
    out[selected] = result[welded[selected]]
    return out


def normals(x, t, original, authored, panel=None, *, carrier=None, attached=None):
    # Use corner angles so a dense cut or a thin triangle on one side of
    # a chart boundary cannot dominate the normal on the other side.
    tri = x[t]
    u = np.roll(tri, -1, axis=1) - tri
    v = np.roll(tri, 1, axis=1) - tri
    cross = np.cross(u, v)
    angle = np.arctan2(np.linalg.norm(cross, axis=2), np.sum(u * v, axis=2))
    n = np.zeros_like(x)
    faces = unit(cross[:, 0])
    np.add.at(n, t, faces[:, None] * angle[..., None])

    # Merge only the shading accumulators. A seam can have different UVs,
    # tangents, shape keys and visibility even when it shades continuously.
    ids, first = np.unique(t, return_index=True)
    source = original.reshape(-1, 3)[first]
    direction = unit(authored.reshape(-1, 3)[first])
    pairs = cKDTree(x[ids]).query_pairs(1.0e-5, output_type="ndarray")
    i, j = pairs.T
    if len(pairs):
        same = np.linalg.norm(source[i] - source[j], axis=1) < 1.0e-3
        same &= np.sum(direction[i] * direction[j], axis=1) > 0.9998
        # Do not average opposed sides of a folded or double-sided sheet.
        same &= np.sum(n[ids[i]] * n[ids[j]], axis=1) > 0.0
        i, j = ids[pairs[same]].T

    def combine(values):
        left, right = values[i], values[j]
        np.add.at(values, i, right)
        np.add.at(values, j, left)
        return values

    combine(n)
    weak = np.linalg.norm(n[ids], axis=1) < 1.0e-10
    if weak.any():
        good = ids[~weak]
        if not len(good):
            raise ValueError("No usable cloth normals")
        bad = ids[weak]
        n[bad] = n[good[cKDTree(x[good]).query(x[bad])[1]]]
    reference = np.zeros_like(n)
    reference[ids] = direction
    n = unit(n)
    result = _smooth_short_edges(x, t, n, reference, faces, combine)
    if attached is not None and attached.any():
        panel = attached if panel is None else panel | attached
    if panel is not None and panel.any():
        result = _panel_normals(x, t, reference, n, result, faces, panel, i, j, attached)
    if carrier is not None and (carrier[t] != x[t]).any():
        # Only affected triangles and their immediate fan can change the
        # highlight. Follow the same continuous seams as the normals above.
        # AnalyzedWriter casts millimetres to Vector3 before dividing by
        # 1000. Sub-precision changes must not extend the affected region.
        local = (carrier.astype(np.float32) / 1000. != x.astype(np.float32) / 1000.).any(1)
        for _ in range(2):
            local[t[local[t].any(1)]] = True
            combine(local)
        if not local[ids].all():
            fixed = normals(carrier, t, original, authored, panel, attached=attached)
            result[~local] = fixed[~local]
    return result
