"""Measure stock clipping only where vanilla skin provides a surface."""
import numpy as np
from compare_af_bases import closest_surface


class VanillaSurface:
    def __init__(self, triangles):
        t = self.triangles = np.asarray(triangles, dtype=float)
        if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(t).all():
            raise ValueError("Expected vanilla skin triangles in mm")
        n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
        self.normal = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        _, ids = np.unique(t.reshape(-1, 3).round(4), axis=0, return_inverse=True)
        ids = ids.reshape(-1, 3)
        edges = np.sort(ids[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), axis=1)
        keys, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
        self.open_edge = (counts[inverse] == 1).reshape(-1, 3)
        self.open_vertex = np.isin(ids, keys[counts == 1])

    def gap(self, points):
        if not len(points):
            return np.empty(0)
        _, f, b = closest_surface(points, self.triangles)
        hit = np.einsum("ni,nij->nj", b, self.triangles[f])
        signed = np.einsum("ni,ni->n", points-hit, self.normal[f])
        # An open cut does not support extrapolating the skin indefinitely.
        edge = ((b < 1e-7) & self.open_edge[f]).any(axis=1)
        vertex = ((b > 1-1e-7) & self.open_vertex[f]).any(axis=1)
        # Keep a normal-dominated inward hit at a cut (e.g. a turned-in cuff).
        # A predominantly tangential offset instead projects through missing skin.
        tangent2 = np.sum((points-hit)**2, axis=1) - signed**2
        uncertain = (edge | vertex) & (tangent2 > signed**2)
        return np.where(uncertain, np.abs(signed), signed)
