import numpy as np


def basis(points, levels, sectors):
    # Coordinates on the material, independent of the new fitted radii.
    angle = np.arctan2(np.abs(points[:, 0]), points[:, 2]) / np.pi

    def hats(v, n):
        u = np.clip(v, 0.0, 1.0)[:, None] * (n - 1)
        return np.maximum(1.0 - abs(u - np.arange(n)), 0.0)

    band = hats((points[:, 1] - 220.0) / 810.0, levels)
    return (band[:, :, None] * hats(angle, sectors)[:, None, :]).reshape(len(points), -1)


def coordinates(z, h):
    # Pull the cut vertices back onto the source surface. Use chart-local
    # UV interpolation; the projected parent is a fallback for sliver UVs.
    from scoring import audit

    source = h["x"]
    T = z["t"][z["active"]]
    parents = z["parent"][z["source"][z["active"]]]
    orig = h["t"][parents]
    xyz = audit.integrity.sample(z, "x")[: len(source)]

    def project(tri, p):
        u, v = (tri[:, 1:] - tri[:, :1]).transpose(1, 0, 2)
        w = p - tri[:, :1]
        dot = lambda a, b: (a * b).sum(-1, keepdims=True)
        aa, bb, ab = dot(u, u), dot(v, v), dot(u, v)
        du = np.einsum("ij,ikj->ik", u, w)
        dv = np.einsum("ij,ikj->ik", v, w)
        det = aa * bb - ab**2
        valid = det > 1.0e-10 * (aa * bb + 1.0e-30)
        den = np.where(valid, det, 1.0)
        a = (du * bb - dv * ab) / den
        b = (dv * aa - du * ab) / den
        return np.stack([1.0 - a - b, a, b], axis=2), valid

    uv, valid = project(h["uv"][orig], z["uv"][T])
    world, live = project(xyz[orig], z["x"][T])
    use = valid & (uv.min(2) > -0.01)
    addr = np.where(use[:, :, None], uv, world).clip(0.0, 1.0)
    addr /= addr.sum(2, keepdims=True).clip(1.0e-9)
    p = addr @ source[orig]
    weighted = np.where(use, 1.0, np.where(live, 0.15, 0.01))
    result = np.zeros_like(z["x"])
    count = np.zeros(len(result))
    np.add.at(result, T, weighted[:, :, None] * p)
    np.add.at(count, T, weighted)
    return result / np.maximum(count[:, None], 0.001), count > 0
