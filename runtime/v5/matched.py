import numpy as np


def pairs(x, w, t):
    # Both ends of a common source edge need the same position and weights.
    ids = np.unique(np.column_stack([x.round(4), w.round(6)]), axis=0, return_inverse=True)[1].ravel()
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = np.where((ids[edges[:, 0]] > ids[edges[:, 1]])[:, None], edges[:, ::-1], edges)
    _, idx, count = np.unique(ids[edges], axis=0, return_inverse=True, return_counts=True)
    idx = idx.ravel()
    p = np.argsort(idx)
    left, right = edges[p[count[idx[p]] == 2].reshape(-1, 2)].transpose(1, 0, 2)
    out = np.unique(np.sort(np.c_[left.ravel(), right.ravel()], axis=1), axis=0)
    return out[out[:, 0] != out[:, 1]].T
