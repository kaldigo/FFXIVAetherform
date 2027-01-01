"""Bibo shader channels shared by bare AF bodies and the V5 skin writer."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _atlas():
    from scipy.spatial import cKDTree

    with np.load(Path(__file__).with_name("legacy.npz")) as source:
        faces = source["triangles"]
        marks = source["decal"][faces]
        patch = np.ptp(marks, axis=1).max(axis=1) > 1e-6
        parked = marks[~patch][0, 0]
        if not np.all(marks[~patch] == parked):
            raise ValueError("Ambiguous Legacy blank coordinate")
        tri = source["uv"][faces[patch]]
        return parked, tri, marks[patch], cKDTree(tri.mean(axis=1)), np.linalg.pinv(tri[:, 1:] - tri[:, :1])


def skin_streams(t, positions, attrs, *, back_uv):
    """Only a torso can supply back coordinates. Other draws use the blank texel."""
    parked, tri, marks, tree, inverse = _atlas()
    # Bibo and YAB encode -dP/dV. Keep the original handedness.
    attrs[:, 8:11] = 255 - attrs[:, 8:11]
    attrs[:, 20:24] = parked.astype("<f2").view("u1")
    if back_uv is None:
        return t, positions, attrs

    # Locate the authored island in primary UV space, including its blank
    # margin. Extrapolate the edge triangles as in the bare-body generator.
    query = back_uv % 1
    near = np.flatnonzero(tree.query(query)[0] < 0.04)
    _, ids = tree.query(query[near], k=min(64, len(tri)))
    local = query[near, None] - tri[ids, 0]
    pair = np.einsum("vki,vkij->vkj", local, inverse[ids])
    bary = np.concatenate([1 - pair.sum(axis=2, keepdims=True), pair], axis=2)
    projected = np.maximum(bary, 0)
    projected /= projected.sum(axis=2, keepdims=True)
    closest = np.einsum("vki,vkij->vkj", projected, tri[ids])
    error = np.linalg.norm(closest - query[near, None], axis=2)
    best = error.argmin(axis=1)
    rows = np.arange(len(near))
    decal = np.tile(parked, (len(query), 1))
    decal[near] = np.einsum("vi,vij->vj", bary[rows, best], marks[ids[rows, best]])
    on_patch = np.zeros(len(query), bool)
    on_patch[near] = error[rows, best] < 0.014
    active = on_patch[t].all(axis=1)
    if not active.any():
        raise ValueError("Missing Legacy decal island")

    # Split only render vertices on the island boundary. Keep AF face
    # addresses, primary UVs, positions and packed skinning unchanged.
    used = np.unique(t[active])
    seam = np.intersect1d(used, t[~active])
    if len(attrs) + len(seam) > 65535:
        raise ValueError("Legacy decal split exceeds vertex limit")
    remap = np.arange(len(attrs))
    remap[seam] = len(attrs) + np.arange(len(seam))
    t[active] = remap[t[active]]
    attrs = np.vstack([attrs, attrs[seam]])
    attrs[remap[used], 20:24] = decal[used].astype("<f2").view("u1")
    return t, np.vstack([positions, positions[seam]]), attrs
