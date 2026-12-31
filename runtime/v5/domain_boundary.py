import numpy as np


def closed(required, parent, bc):
    required = np.asarray(required)
    parent = np.asarray(parent)
    bc = np.asarray(bc)
    if bc.shape != (len(parent), 3, 3) or not np.all(np.isfinite(bc)):
        raise ValueError("Malformed AF coordinates")
    if np.any(parent < 0) or not np.array_equal(np.unique(parent), required):
        raise ValueError("Wrong face domain")
    if np.min(bc, initial=0.0) < -1.0e-8 or np.max(abs(bc.sum(2) - 1.0), initial=0.0) > 1.0e-8:
        raise ValueError("Address outside AF chart")
    # The common case needs no sorting or determinant.
    identity = np.all(bc == np.eye(3), axis=(1, 2))
    unique = np.bincount(parent)[parent] == 1
    subset = ~(identity & unique)
    if not subset.any():
        return
    idx, ids = np.unique(parent[subset], return_inverse=True)
    ids = ids.ravel()
    tri = bc[subset]
    if np.any(np.linalg.det(tri) <= 0.0):
        raise ValueError("Reversed AF subdivision")
    u, v = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)
    part = ids.repeat(3)
    scale = 10**9
    a, b = [np.rint(x * scale).astype(np.int64) for x in (u, v)]
    if np.any((a == b).all(1)):
        raise ValueError("Collapsed AF subdivision edge")
    edge = (a == 0) & (b == 0)
    outer = edge.any(1)
    which = edge[outer].argmax(1)
    j = (which + 2) % 3
    span = b[outer, j] - a[outer, j]
    if np.any(span <= 0):
        raise ValueError("Reversed AF boundary")
    block = part[outer] * 3 + which
    order = np.lexsort((a[outer, j], block))
    count = np.bincount(block, minlength=3 * len(idx))
    if not np.all(count > 0):
        raise ValueError("Incomplete AF perimeter")
    last = count.cumsum() - 1
    first = last - count + 1
    start = a[outer, j][order]
    end = b[outer, j][order]
    if np.any(start[first]) or np.any(end[last] != scale):
        raise ValueError("Truncated AF side")
    breaks = np.flatnonzero(start[1:] != end[:-1])
    if not np.array_equal(breaks, last[:-1]):
        raise ValueError("Missing or overlapping AF side")
    inner = ~outer
    if not inner.any():
        return
    keys = np.column_stack((part[inner], a[inner, 1:], b[inner, 1:]))
    rev = keys[:, [0, 3, 4, 1, 2]]

    def ordered(x):
        return x[np.lexsort(x.T[::-1])]

    if not np.array_equal(ordered(keys), ordered(rev)):
        raise ValueError("Unpaired AF subdivision edge")
