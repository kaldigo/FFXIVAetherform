import numpy as np
from unbend import unit
from unbend import normal
from unbend import dot


def barrier(q, ref, inv, x):
    from race import pbd
    from fit import racepos

    # Test both the tessellated sheet and the parent cells. A healthy set
    # of split faces does not guarantee a healthy parent and vice versa.
    raw = ref["x"]
    if all(k in pbd for k in ref["names"]):
        raw = racepos(raw, ref["w"], ref["names"])
    active = ref["active"]
    source = normal(raw[ref["t"]])
    fine = q["active"]
    f = q["parent"][q["source"][fine]]
    dirs = np.vstack((source[f], source[active]))
    use = np.linalg.norm(dirs, axis=1) > 0.01
    dirs = unit(dirs[use])
    weight = q["sw"][: len(raw)]
    if np.all(weight[:, 0] == 1.0):
        parents = q["sample"][: len(raw), 0][ref["t"][active]]
        t = inv[np.vstack((q["t"][fine], parents))][use]

        def measure(y):
            return dot(dirs, normal(y[t]))

        def neighbours(bad):
            return np.unique(t[bad])
    else:
        # After the AF cut a material corner can be a point on a new
        # triangle. Limit motion of all contributing vertices together.
        from scipy.sparse import coo_matrix, vstack, eye

        src = inv[q["sample"][: len(raw)]]
        Q = coo_matrix(
            (weight.ravel(), (np.arange(len(raw)).repeat(3), src.ravel())), shape=(len(raw), len(x))
        ).tocsr()
        Q.eliminate_zeros()
        cells = np.vstack((inv[q["t"][fine]], ref["t"][active] + len(x)))[use]
        support = vstack((eye(len(x)), Q), format="csr")[cells.ravel()]

        def measure(y):
            return dot(dirs, normal((support @ y).reshape(-1, 3, 3)))

        def neighbours(bad):
            return np.unique(support[bad.repeat(3)].indices)

    original = measure(x)

    def restrict(y, ids, step):
        candidate = np.zeros_like(x)
        candidate[ids] = step
        current = measure(y)
        # Preserve at least 8% of the original projected area. Already
        # distorted charts remain free to recover, never to invert further.
        floor = np.minimum(current, np.maximum(0.08 * original, 0.25 * current))
        if np.all(measure(y + candidate) >= floor - 1.0e-9):
            return step
        weight = np.ones(len(x))
        for _ in range(16):
            trial = y + weight[:, None] * candidate
            bad = measure(trial) < floor - 1.0e-9
            if not np.any(bad):
                return weight[ids, None] * step
            # Backtrack over the three common addresses. A seam, UV duplicate
            # or locked attachment never receives its own correction.
            k = neighbours(bad)
            weight[k] *= 0.5
        # A cell already at its floor can reject every nonzero inward
        # step. Freeze its support exactly, then check the incident cells.
        # This keeps unrelated panels free to move even if a tiny reversed
        # cell would otherwise reduce the whole step almost to zero.
        for _ in range(32):
            bad = measure(y + weight[:, None] * candidate) < floor - 1.0e-9
            if not np.any(bad):
                return weight[ids, None] * step
            weight[neighbours(bad)] = 0.0
        # Bound work on long chains and retain the global safety check.
        for _ in range(24):
            weight *= 0.5
            if np.all(measure(y + weight[:, None] * candidate) >= floor - 1.0e-9):
                return weight[ids, None] * step
        return np.zeros_like(step)

    return restrict
