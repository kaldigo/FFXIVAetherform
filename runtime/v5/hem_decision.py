from folded_band import protection
import numpy as np
from folded_edge import insert
from material_barrier import contacts
from material_policy import reversals
from sewn_span import continuous
from bend_segments import refine


def seat(
    q, pin, b, reference, patch, sewn, anchors, *, repair, split, subdivide, rounds=2, join=12.0, report=None
):
    evidence = {} if report is None else report

    def original(reason):
        evidence["method"] = reason
        return sewn, anchors, None

    new = anchors[len(pin) :]
    if not len(new):
        return original("no split")
    t = sewn["t"][sewn["active"]]
    i, j, w = contacts(sewn["x"][t])
    if not len(i):
        return original("clear")
    affected = np.isin(t, new).any(1)
    live = affected[i] | affected[j]
    if not live.any():
        return original("clear seam")
    count = int(np.isin(new, t[np.r_[i[live], j[live]]]).sum())
    evidence.update(affected=count, added=int(len(new)))
    if repair and count * 2 > len(new):
        return original("curved support")
    # A crossing that misses the secured edge cannot justify extending
    # protection across the rest of the garment.
    parents = sewn["parent"][sewn["source"][sewn["active"]]]
    active = np.unique(parents[np.r_[i[live], j[live]]])
    tag = continuous(reference, pin, join=join)
    direct = np.any(tag[active] >= 3)
    follower = {}
    extended, locks = insert(q, pin, b, reference, patch, split, rounds=rounds, radius=10.0, info=follower)
    linked = follower.get("followers", 0)
    evidence.update(followers=linked)
    if not linked:
        return original("single sided")
    if not direct:
        # A partial backing with no triangle pairs can still carry a seam.
        # Accept a material correction only if a substantial portion has
        # a companion, or the new seam already has fewer clashes.
        t2 = extended["t"][extended["active"]]
        a, c, d = contacts(extended["x"][t2])
        on = np.isin(t2, locks[len(pin) :]).any(1)
        if linked * 3 < len(new) and d[on[a] | on[c]].sum() + 0.1 >= w[live].sum():
            return original("isolated")
    if not direct or reversals(q["x"], reference).any():
        evidence["method"] = "matched edge"
        return extended, locks, None
    steps = []
    result = refine(
        extended, locks, b, tag, subdivide, level=0.35, rounds=3, minimum=16.0, free=True, stats=steps
    )
    evidence.update(method="supported band", core=int((tag == 3).sum()), spacing=steps)
    return result, locks, tag
