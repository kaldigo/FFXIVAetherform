import check_contact as c
import integrity
from area import mask, patches
from probe import span
from build import normal

render = None

import numpy as np
from scipy.spatial import cKDTree
from build import unit
from shape_audit521 import norm


def linked(z):
    if len(z) < 2:
        return np.array([], int), np.array([], int), np.empty((0, 3)), np.array([])
    centres = z.mean(1)
    n = unit(normal(z))
    i, j = cKDTree(centres).query(centres, k=min(len(centres), 40))[1][:, 1:].shape
    a = np.repeat(np.arange(i), j)
    b = cKDTree(centres).query(centres, k=min(len(centres), 40))[1][:, 1:].ravel()

    def dot(x, y):
        return (x * y).sum(1)

    d = dot(n[a], n[b])
    use = abs(d) > 0.9
    a, b, d = a[use], b[use], d[use]
    dist = dot(centres[b] - centres[a], n[b]) / d
    use = (abs(dist) > 0.2) & (abs(dist) < 12)
    a, b, dist = a[use], b[use], dist[use]
    p = centres[a] + n[a] * dist[:, None]
    A, B, C = z[b].transpose(1, 0, 2)
    D = norm(normal(z[b]))
    h = n[b] / np.maximum(D[:, None], 1.0e-9)
    s = dot(h, np.cross(p - A, C - A))
    t = dot(h, np.cross(B - A, p - A))
    use = (s >= 0) & (t >= 0) & (s + t <= 1)
    for j in range(3):
        for l in range(3):
            use &= norm(z[a, j] - z[b, l]) > 0.01
    order = np.argsort(abs(dist))
    order = order[use[order]]
    k = order[np.unique(a[order], return_index=True)[1]]
    return a[k], b[k], np.column_stack([1 - s - t, s, t])[k], dist[k]
