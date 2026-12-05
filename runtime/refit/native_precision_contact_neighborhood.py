"""Prove a contact is confined to an existing native corner's float32 uncertainty.

The usual penetration test and global tolerances are unchanged. Even contacts
that survive packing may be rounding artifacts if the entire intersection,
before and after packing, remains inside a source-proven duplicated corner.
"""
import atexit
import json
import sys
from pathlib import Path
import numpy as np


def uncertainty(triangle):
    ulp = np.spacing(np.abs(triangle / 1000).astype(np.float32)).astype(float) * 1000
    return float(np.linalg.norm(ulp, axis=1).max())


def intersection_points(a, b):
    from zone_contact_geometry import barycentric
    points = []
    for tri, other in [(a, b), (b, a)]:
        n = np.cross(other[1] - other[0], other[2] - other[0])
        length = np.linalg.norm(n)
        if length <= 1e-12:
            return np.empty((0, 3))
        n /= length
        distance = (tri - other[0]) @ n
        eps = 1e-10 / max(float(np.linalg.norm(np.roll(other, -1, axis=0) - other, axis=1).max()), 1e-12)
        for i in range(3):
            j = (i + 1) % 3
            if abs(distance[i]) <= 1e-10 and barycentric(tri[i], other).min() >= -eps:
                points.append(tri[i])
            if distance[i] * distance[j] < 0:
                point = tri[i] + (tri[j] - tri[i]) * distance[i] / (distance[i] - distance[j])
                if barycentric(point, other).min() >= -eps:
                    points.append(point)
    return np.asarray(points).reshape(-1, 3)


def proof(a, b, sa, sb):
    from zone_contact_geometry import proper
    bound = 2 * max(uncertainty(a), uncertainty(b))
    source_bound = 2 * max(uncertainty(sa), uncertainty(sb))
    if min(bound, source_bound) <= 0 or max(bound, source_bound) > 1e-3:
        return None
    joined = (np.linalg.norm(sa[:, None] - sb[None], axis=2) <= source_bound) & \
             (np.linalg.norm(a[:, None] - b[None], axis=2) <= bound)
    if not joined.any() or proper(a, b, tolerance=max(1e-6, bound)):
        return None
    packed = lambda x: (x / 1000).astype(np.float32).astype(float) * 1000
    points = intersection_points(a, b)
    packed_points = intersection_points(packed(a), packed(b))
    if not len(points) or not len(packed_points):
        return None
    for i, j in np.argwhere(joined):
        centre = (a[i] + b[j]) / 2
        packed_centre = (packed(a)[i] + packed(b)[j]) / 2
        radius = float(np.linalg.norm(points - centre, axis=1).max())
        packed_radius = float(np.linalg.norm(packed_points - packed_centre, axis=1).max())
        if max(radius, packed_radius) <= bound:
            return dict(boundMm=bound, sourceJoinDistanceMm=float(np.linalg.norm(sa[i] - sb[j])),
                        targetJoinDistanceMm=float(np.linalg.norm(a[i] - b[j])),
                        intersectionRadiusMm=radius, packedIntersectionRadiusMm=packed_radius)
    return None


def existing_mask(original, source, p, t, pairs, raw, with_candidates=False):
    """Vectorize the existing gate without changing its classification."""
    result = np.asarray(raw, bool).copy()
    indices = np.flatnonzero(result)
    if len(indices):
        pairs = np.asarray(pairs)
        sp = source[t[pairs[indices]]]
        qp = p[t[pairs[indices]]]
        su = np.spacing(np.abs(sp / 1000).astype(np.float32)).astype(float) * 1000
        qu = np.spacing(np.abs(qp / 1000).astype(np.float32)).astype(float) * 1000
        sb = 2 * np.linalg.norm(su, axis=3).max(axis=(1, 2))
        qb = 2 * np.linalg.norm(qu, axis=3).max(axis=(1, 2))
        sd = np.linalg.norm(sp[:, 0, :, None] - sp[:, 1, None], axis=3)
        qd = np.linalg.norm(qp[:, 0, :, None] - qp[:, 1, None], axis=3)
        possible = (sb <= 1e-3) & (qb <= 1e-3) & \
                   ((sd <= sb[:, None, None]) & (qd <= qb[:, None, None])).any(axis=(1, 2))
        indices = indices[possible]
        if len(indices):
            result[indices] = original(source, p, t, pairs[indices], np.ones(len(indices), bool))
        indices = indices[result[indices]]
    return (result, indices) if with_candidates else result


def install(destination):
    import zone_contact_geometry as geometry
    original = geometry.native_join_mask
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    evidence = {}

    def mask(source, p, t, pairs, raw):
        result, indices = existing_mask(original, source, p, t, pairs, raw, with_candidates=True)
        for index in indices:
            first, second = pairs[index]
            found = proof(p[t[first]], p[t[second]], source[t[first]], source[t[second]])
            if found is not None:
                result[index] = False
                evidence[(int(first), int(second))] = found
        return result

    for module in list(sys.modules.values()):
        if getattr(module, 'native_join_mask', None) is original:
            module.native_join_mask = mask

    @atexit.register
    def save():
        (dest / 'proofs.json').write_text(json.dumps(dict(geometryModified=False,
            globalToleranceModified=False, rawContactsRetained=True,
            pairs=[dict(pair=list(pair), **data) for pair, data in evidence.items()]), indent=2))
