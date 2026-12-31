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
