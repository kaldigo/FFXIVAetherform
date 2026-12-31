import numpy as np
from coupled_repair import solve
from unbend import matrices
from unbend import normal
from unbend import dot
from unbend import unit
from unbend import length
from independent_repairs import material_pairs
from race import pbd
import scoring


def reversals(x, ref):
    T = ref["t"][ref["active"]]
    source = (
        scoring.racepos(ref["x"], ref["w"], ref["names"]) if all(k in pbd for k in ref["names"]) else ref["x"]
    )
    inverted = np.zeros(0, bool)
    if len(T) >= 40:
        a, c, bc, gap = scoring.audit.linked(source[T])
        f = x[T[a]]
        shift = np.einsum("ij,ijk->ik", bc, x[T[c]]) - f.mean(1)
        inverted = dot(unit(normal(f)), shift) * np.sign(gap) < -0.1
    return inverted


def conditions(z, ref, pin, b):
    flags = matrices(z, ref, pin)[6]
    n = len(z["t"])
    x = scoring.audit.integrity.sample(z, "x")[: len(ref["x"])]
    i, j = material_pairs(ref)
    inverted = reversals(x, ref)
    exposure = scoring.measure(z["x"][z["t"][z["active"]]], b["x"][b["t"]], 0.5)
    return (
        np.r_[exposure[0], exposure[1], exposure[4], flags[:n].sum(), flags[n:].sum()],
        length(x[i] - x[j]),
        inverted,
    )


def feasible(old, new):
    a, dist, flip = old
    b, gap, rev = new
    return bool((b <= a + 0.001).all() and (gap <= dist + 1.0e-6).all() and not (rev & ~flip).any())


def correct(z, ref, pin, b, skin=False, local=False, isolate=False, spacing=False):
    q, meta = solve(z, ref, pin, b, skin=skin, local=local, isolate=isolate, spacing=spacing)
    if q is z:
        return z, {}
    # The linear solve uses a common unknown at each welded position.
    # Verify again on the exact output and on all sampled source edges.
    before = matrices(z, ref, pin)[6]
    after = matrices(q, ref, pin)[6]
    if (after & ~before).any():
        return z, {}
    a, c = material_pairs(ref)

    def sep(t):
        p = scoring.audit.integrity.sample(t, "x")
        return length(p[a] - p[c])

    if np.any(sep(q) > sep(z) + 1.0e-6):
        return z, {}
    return q, meta
