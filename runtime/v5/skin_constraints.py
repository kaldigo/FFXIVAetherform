import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def targets(join, names):
    w = np.zeros((len(join["vertices"]), len(names)))
    for col, k in enumerate(join["palette"]):
        if join["weights"][:, col].any():
            w[:, names.index(k)] += join["weights"][:, col]
    assert np.all(w.sum(1) == 255) and (np.count_nonzero(w, axis=1) <= 8).all()
    return w


def constrain(W, p, ids, X, T, names, join, reach, support, scale):
    src = join["vertices"]
    if not len(src):
        return W
    assert np.max(np.linalg.norm(X[src] - join["positions"], axis=1)) < 0.01
    pin, first, rev = np.unique(ids[src], return_index=True, return_inverse=True)
    raw = targets(join, names) / 255
    assert np.array_equal(raw[first][rev.ravel()], raw)
    exact = raw[first]
    if scale > 0:
        # Spread only the change from the generated solution. Use intrinsic distance
        # to avoid leaking corrections to a close but disconnected layer.
        a, b = np.unique(np.sort(ids[T[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2), axis=1), axis=0).T
        delta = p[a] - p[b]
        length = np.maximum(1, np.linalg.norm(delta, axis=1))
        vertical = (delta[:, 1] / length) ** 2
        span = (reach[a] + reach[b]) * 0.5
        radius = np.clip(scale * (span[:, 0] * vertical + span[:, 1] * (1 - vertical)), 5, 50)
        cost = length / radius * (1 + np.square(support[a] - support[b]).sum(1))
        G = coo_matrix((cost, (a, b)), shape=(len(p),) * 2).tocsr()
        dist = dijkstra(G, directed=False, indices=pin, limit=3)
        influence = np.exp(-(dist**2) * 0.5)
        influence /= np.maximum(influence.sum(0), 1e-9)
        falloff = np.exp(-(dist.min(0) ** 2) * 0.5)[:, None]
        W = np.maximum(0, W + falloff * (influence.T @ (exact - W[pin])))
        W /= W.sum(1, keepdims=True)
    W[pin] = exact
    return W
