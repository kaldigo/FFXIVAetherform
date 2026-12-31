import numpy as np


def alternative(chart, xyz, points, face, gap, limit=0.06):
    # The inverse race transform can shift an attached point across a
    # chart split. Only allow another address on the exact physical edge.
    failed = np.flatnonzero(gap >= 0.025)
    if not len(failed):
        return {}
    result = {}
    for k in failed:
        cell = face[k]
        for left, right in ((0, 1), (1, 2), (2, 0)):
            a, b = xyz[cell, [left, right]]
            v = b - a
            if v @ v < 1.0e-12:
                continue
            t = np.clip((points[k] - a) @ v / (v @ v), 0.0, 1.0)
            if np.linalg.norm(points[k] - a - t * v) > limit:
                continue
            i = np.all(np.abs(xyz - a) < 1.0e-5, axis=2)
            j = np.all(np.abs(xyz - b) < 1.0e-5, axis=2)
            pair = np.flatnonzero(i.any(1) & j.any(1))
            if len(pair) != 2 or cell not in pair:
                continue
            other = pair[0] if pair[1] == cell else pair[1]
            if i[other].sum() != 1 or j[other].sum() != 1:
                continue
            uv = chart[other, [i[other].argmax(), j[other].argmax()]]
            if np.max(abs(uv - chart[cell, [left, right]])) < 1.0e-6:
                continue
            result.setdefault(k, []).append((1.0 - t) * uv[0] + t * uv[1])
    return result


def choose(mask, chart, xyz, points, distance, face, dest, start):
    from v4_skin_export import project_uv

    gap = np.linalg.norm(dest - start, axis=1)
    possible = alternative(chart, xyz, points, face, np.where(distance <= 0.06, gap, 0.0))
    if not possible:
        return start, dest
    start = start.copy()
    dest = dest.copy()
    for j, options in possible.items():
        uv = np.asarray(options)
        edge, bc = project_uv(uv, mask)
        nearest = np.einsum("ij,ijk->ik", bc, mask[edge])
        size = np.linalg.norm(uv - nearest, axis=1)
        i = size.argmin()
        if size[i] < 0.025:
            start[j], dest[j] = nearest[i], uv[i]
    return start, dest
