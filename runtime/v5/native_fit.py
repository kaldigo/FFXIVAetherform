from scipy import sparse
from partial_sheet import sample_cells
from scipy.spatial import cKDTree
from shape_audit521 import norm
import v4_deformation as vd
import json
import numpy as np


def constraints(i, X, t):
    # Use source aliases once so UV splits do not multiply nearby constraints.
    _, ids, aliases = np.unique(X.round(4), axis=0, return_index=True, return_inverse=True)
    tags = aliases.ravel()[t]
    left, right, u, v = sample_cells(X[t], tags)
    n = len(X)
    J = sparse.coo_matrix(
        (
            np.column_stack([u, -v]).ravel(),
            (np.arange(len(u)).repeat(6), np.column_stack([t[left], t[right]]).ravel()),
        ),
        shape=(len(u), n),
    )
    a, b = ids[cKDTree(X[ids]).query_pairs(12, output_type="ndarray")].T
    # Couple changes relative to the guide, excluding edges within the same face.
    edges = np.sort(tags[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    pairs = np.sort(aliases.ravel()[np.column_stack([a, b])], 1)
    mask = ~np.isin(pairs[:, 0] * n + pairs[:, 1], edges[:, 0] * n + edges[:, 1])
    a, b = a[mask], b[mask]
    strength = 6 * np.maximum(0, 1 - norm(X[a] - X[b]) / 12) ** 2
    P = sparse.coo_matrix(
        (np.r_[strength, -strength], (np.tile(np.arange(len(a)), 2), np.r_[a, b])), shape=(len(a), n)
    )
    shared = sparse.vstack([J * 5, P], format="csr")
    detail = json.load(open(("hierarchy/detect/details" if i < 5 else "broad/routed") + str(i) + ".json"))
    gain = np.full(n, 2.5)
    for r in detail:
        if r["kind"] in ("rigid-shell", "seam-supported"):
            np.minimum.at(gain, t[r["faces"]].ravel(), 0.08 if r["kind"] == "rigid-shell" else 0.7)
    return shared, sparse.diags(gain)


def fit(i, X, t, guide, method, ops=None):
    if method == "ring":
        return guide
    seams = vd.positional_pairs(X, X)
    if method == "arap":
        return vd.arap(X, t, guide, seams)[0]
    shared, mat = constraints(i, X, t) if ops is None else ops
    C = {"shared": shared, "material": mat, "combined": sparse.vstack([shared, mat], format="csr")}[method]
    return vd.arap(X, t, guide, seams, contour=(C, C @ guide))[0]


def localized(i, X, t, guide, ops=None):
    # Preserve the original single-layer solution at every skin-facing vertex.
    plain = fit(i, X, t, guide, "arap")
    d = np.load(("hierarchy/suite4/" if i < 4 else "waist/" if i == 4 else "broad/") + f"zone{i}.npz")[
        "distance"
    ]
    assert len(d) == len(t)
    _, inv = np.unique(X.round(4), axis=0, return_inverse=True)
    inv = inv.ravel()
    dist = np.full(len(X), np.inf)
    np.minimum.at(dist, inv[t], np.nan_to_num(d, nan=0)[:, None])
    shared, _ = constraints(i, X, t) if ops is None else ops
    active = np.unique(shared.indices)
    if not len(active):
        return plain
    near = cKDTree(X[active]).query(X)[0]
    mobility = np.clip((dist[inv] - 6) / 12, 0, 1) * np.clip(1 - near / 32, 0, 1)
    mobility = mobility**2 * (3 - 2 * mobility)
    if mobility.max() == 0:
        return plain
    both = fit(i, X, t, guide, "shared", (shared, None))
    return plain + mobility[:, None] * (both - plain)
