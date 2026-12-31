import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from slot_curve import common


def ordered_regions(body, fit):
    src, t = body["positions"], body["triangles"]
    top = body["group"] == "top"
    rim = common(src, t[top], src, t[~top])
    x, tri = fit["positions"], fit["triangles"]
    delta, s = cKDTree(x).query(src[rim])
    if delta.max() > 0.01:
        raise ValueError("Fitting surface does not carry the authored waist")
    barrier = set(map(tuple, np.sort(s, axis=1)))
    edges = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    key, idx, cnt = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    if not barrier.issubset(map(tuple, key)):
        raise ValueError("Missing waist segments on the supplied fitting mesh")
    rank = np.argsort(idx.ravel(), kind="stable") // 3
    start = np.cumsum(cnt) - cnt
    chosen = (cnt == 2) & np.array([tuple(e) not in barrier for e in key])
    start = start[chosen]
    adj = coo_matrix((np.ones(len(start)), (rank[start], rank[start + 1])), (len(tri), len(tri)))
    n, label = connected_components(adj, directed=False)
    _, owner = cKDTree(src[t].mean(1)).query(x[tri].mean(1))
    tag = np.bincount(label, weights=top[owner]) > np.bincount(label) / 2
    selected = tag[label]
    actual = common(x, tri[selected], x, tri[~selected])
    if set(map(tuple, actual)) != barrier:
        raise ValueError("The fitting waist is not a single matching edge cut")
    return np.where(selected, "top", "legs")


def transfer_uv(body, fit, group):
    # At a UV seam two coincident corners have different addresses.
    # Query just inside each triangle and evaluate its actual corner on
    # that chart. Keep exact source UVs wherever topology is unchanged.
    from compare_af_bases import closest_surface, point_triangle

    x, t = fit["positions"], fit["triangles"]
    src, faces, uv = body["positions"], body["triangles"], body["uv"]
    u = np.empty((*t.shape, 2))
    for key in np.unique(group):
        idx = np.flatnonzero(group == key)
        ref = faces[body["group"] == key]
        a = x[t[idx]]
        probe = a + (a.mean(1, keepdims=True) - a) * 0.0005
        _, owners, _ = closest_surface(probe.reshape(-1, 3), src[ref])
        q = ref[owners].reshape(len(a), 3, 3)
        _, bc = point_triangle(a, src[q])
        values = np.einsum("ijk,ijkc->ijc", bc, uv[q])
        # If a remeshed triangle straddles an island, project all three
        # corners onto the island of its centre rather than interpolating
        # across unrelated texels.
        size = np.linalg.norm(np.ptp(uv[ref], axis=1), axis=1)
        unusual = np.linalg.norm(np.ptp(values, axis=1), axis=1) > max(0.08, 2 * np.percentile(size, 99.8))
        if unusual.any():
            _, seed, _ = closest_surface(a[unusual].mean(1), src[ref])
            centers = uv[ref].mean(1)
            tree = cKDTree(centers)
            for i, j in zip(np.flatnonzero(unusual), seed):
                local = ref[tree.query_ball_point(centers[j], 0.055)]
                dist, bary = point_triangle(a[i, :, None, :], src[local][None])
                nearest = dist.argmin(1)
                values[i] = np.einsum("ij,ijc->ic", bary[np.arange(3), nearest], uv[local[nearest]])
        u[idx] = values
    return u


def compile_surface(body, fit, atlas):
    if "uv" in fit and np.array_equal(body["triangles"], fit["triangles"]):
        # Keep the original visible surface for the neutral limb cuts.
        return body, fit, atlas
    group = ordered_regions(body, fit)
    t = fit["triangles"]
    if not np.array_equal(t, atlas["bodyTriangles"]):
        raise ValueError("Mismatched fitting topology and correspondence")
    uv = transfer_uv(body, fit, group)
    # Split render vertices at chart boundaries, keeping collision and
    # atlas faces in their original order and the same physical positions.
    addresses = np.c_[t.ravel(), uv.reshape(-1, 2).round(6)]
    _, first, index = np.unique(addresses, axis=0, return_index=True, return_inverse=True)
    original = t.ravel()[first]
    values = {k: fit[k][original] for k in ("positions", "normals", "weights")}
    values.update(
        bones=fit["bones"], uv=uv.reshape(-1, 2)[first], triangles=index.reshape(t.shape), group=group
    )
    order = np.r_[np.flatnonzero(group == "top"), np.flatnonzero(group == "legs")]
    # Native target face numbers run through the top before the lower body.
    values["triangles"] = values["triangles"][order]
    values["group"] = group[order]
    result = dict(
        atlas,
        bodyRegion=group[order],
        bodyTriangles=atlas["bodyTriangles"][order],
        targetUv=values["uv"][values["triangles"]],
        targetNormal=values["normals"][values["triangles"]],
    )
    # The registered vanilla UVs are only for native draw ownership. They
    # never replace the actual destination shader coordinates.
    from zone_binding import skin_uv

    source = atlas["sourcePosition"][atlas["sourceTriangles"]]
    charts = skin_uv(atlas["sourceUv"], source, "ffxiv-mirrored-skin")
    valid = atlas["sourceUvValid"]
    from compare_af_bases import closest_surface

    mapped = atlas["mappedPosition"][result["bodyTriangles"]]
    _, face, bc = closest_surface(mapped.reshape(-1, 3), source[valid])
    result["alignedUv"] = np.einsum("ij,ijk->ik", bc, charts[valid][face]).reshape(-1, 3, 2)
    return values, values, result


def pack(w):
    # Same largest-remainder quantization as the AF body generator.
    a = np.argsort(-w, axis=1, kind="stable")[:, :8]
    q = np.take_along_axis(w, a, axis=1)
    if np.any(q.sum(1) <= 0) or np.any(q < 0) or not np.all(np.isfinite(q)):
        raise ValueError("Invalid support on body vertex")
    q *= 255 / q.sum(1, keepdims=True)
    z = np.floor(q)
    z += np.argsort(np.argsort(z - q, axis=1), axis=1) < (255 - z.sum(1, keepdims=True))
    out = np.zeros_like(w, dtype=np.uint8)
    np.put_along_axis(out, a, z.astype(np.uint8), axis=1)
    return out
