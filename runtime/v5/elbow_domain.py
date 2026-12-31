import numpy as np
from unbend import normal
from unbend import length


def unit(v):
    return v / max(length(v), 1.0e-10)


def sample(x, t, start, end, inward):
    seg = end - start
    scale = length(seg)
    radius = 0.49 * scale
    axis = unit(seg)
    side = unit(np.cross(axis, inward))
    inward = unit(np.cross(side, axis))
    stations = np.array([0.16, 0.28, 0.40, 0.52, 0.64, 0.76])
    rays = np.radians(np.linspace(-65.0, 65.0, 7))[:, None]
    rays = np.cos(rays) * inward + np.sin(rays) * side
    samples = stations[:, None] * seg
    hits = np.zeros((len(samples), len(rays)), bool)
    if scale < 1.0e-6:
        return hits
    T = x[t] - start
    along = (T @ axis) / scale
    # Bound the entire swept cross section in world coordinates.
    lower = samples.min(0) - radius
    upper = samples.max(0) + radius
    use = (along.max(1) >= stations[0] - 1.0e-6) & (along.min(1) <= stations[-1] + 1.0e-6)
    use &= (T.min(1) <= upper).all(1) & (T.max(1) >= lower).all(1)
    ids = np.flatnonzero(use)
    for j in range(0, len(ids), 1024):
        tri = T[ids[j : j + 1024]]
        a, b, c = tri.transpose(1, 0, 2)
        e = b - a
        f = c - a
        z = np.cross(rays[:, None, :], f)
        det = np.einsum("bni,ni->bn", z, e)
        valid = abs(det) > 0.08 * length(normal(tri)).clip(0.0001)
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
        origin = samples[:, None, :] - a
        u = np.einsum("ani,bni->abn", origin, z) * inv
        cross = np.cross(origin, e)
        v = np.einsum("ani,bi->abn", cross, rays) * inv
        dist = np.einsum("ani,ni->an", cross, f)[:, None, :] * inv
        hit = (u >= -1.0e-6) & (v >= -1.0e-6) & (u + v <= 1.000001) & (dist > 0.0) & (dist < radius)
        hits |= hit.any(2)
        if hits.all():
            break
    return hits


def exposure(x, t, rig, side):
    names = [k + "_" + side for k in ("j_ude_a", "j_ude_b", "j_te")]
    if any(n not in rig for n in names):
        return 0.0
    a, b, c = [rig[n] for n in names]
    if min(length(b - a), length(c - b)) < 70:
        return 0.0
    axis = unit(b - a)
    toward = unit(c - b)
    elbow = toward - axis * np.dot(toward, axis)
    if length(elbow) < 0.02:
        return 0.0
    return 1.0 - sample(x, t, b, c, elbow).mean()
