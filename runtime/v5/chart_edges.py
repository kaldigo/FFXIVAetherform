import numpy as np
from scipy.spatial import cKDTree


def aliases(r, tolerance=0.003):
    # Only equal material supports at both ends qualify. A coincident
    # corner alone, a short edge or the near side of a real gap cannot
    # decide that two layers are a shared chart.
    t = r["t"][r["active"]]
    x = r["x"]
    w = r["w"]
    e = np.unique(np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    e = e[np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) > 4 * tolerance]
    i, j = cKDTree(x[e].mean(1)).query_pairs(tolerance, output_type="ndarray").T
    a, b = e[i], e[j]
    reverse = np.linalg.norm(x[a[:, 0]] - x[b[:, 0]], axis=1) > tolerance
    b[reverse] = b[reverse, ::-1]
    keep = (np.linalg.norm(x[a] - x[b], axis=2) <= tolerance).all(1)
    keep &= (w[a] == w[b]).all((1, 2))
    same = np.stack([a[keep], b[keep]], axis=2).reshape(-1, 2)
    same = same[same[:, 0] != same[:, 1]]
    return np.unique(np.sort(same, axis=1), axis=0).T


def retain_corners(eligible, t, x, links):
    # The cutter preserves points on the rim of each affected UV chart.
    # Expose an interior aliased point on that rim by retaining just one
    # incident source cell. Keep both UVs, positions and skin supports.
    faces = np.flatnonzero(eligible)
    if not len(faces) or not links.size:
        return eligible
    tri = t[faces]
    edges = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    corner = np.setdiff1d(np.intersect1d(links, tri), edges[count == 1])
    if not len(corner):
        return eligible
    cell, slot = np.where(np.isin(tri, corner))
    points = x[tri[cell]]
    size = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    order = np.argsort(size, kind="stable")
    _, first = np.unique(tri[cell[order], slot[order]], return_index=True)
    kept = eligible.copy()
    kept[faces[cell[order[first]]]] = False
    return kept
