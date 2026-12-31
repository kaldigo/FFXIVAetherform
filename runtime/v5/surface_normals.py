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


def normals(x, t, original, authored):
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
    return _smooth_short_edges(x, t, unit(n), reference, faces, combine)
