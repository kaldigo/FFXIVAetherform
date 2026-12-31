import numpy as np
from unbend import unit
from unbend import normal
from unbend import dot
from race import pbd
import scoring


def allowance(z, ref, delta, *, reserve=0.04):
    t = ref["t"][ref["active"]]
    if len(t) < 40:
        return 1.0
    rest = ref["x"]
    if all(k in pbd for k in ref["names"]):
        rest = scoring.racepos(rest, ref["w"], ref["names"])
    a, c, weights, gap = scoring.audit.linked(rest[t])
    if not len(a):
        return 1.0
    orig = scoring.audit.integrity.sample(z, "x")[: len(rest)]
    step = np.einsum("ij,ijk->ik", z["sw"][: len(rest)], delta[z["sample"][: len(rest)]])
    tri_a = t[a]
    tri_c = t[c]
    changing = np.any(step != 0.0, axis=1)
    touched = changing[tri_a].any(1) | changing[tri_c].any(1)
    if not touched.any():
        return 1.0
    A = tri_a[touched]
    B = tri_c[touched]
    weights = weights[touched]
    sign = np.sign(gap[touched])

    def distance(p):
        f = p[A]
        v = np.einsum("ij,ijk->ik", weights, p[B]) - f.mean(1)
        return dot(unit(normal(f)), v) * sign

    start = distance(orig)
    floor = np.where(start < -0.1, -np.inf, np.minimum(reserve, np.maximum(-0.099, start - 0.04)))
    if np.all(distance(orig + step) >= floor):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(9):
        mid = (lo + hi) * 0.5
        if np.all(distance(orig + mid * step) >= floor):
            lo = mid
        else:
            hi = mid
    return lo
