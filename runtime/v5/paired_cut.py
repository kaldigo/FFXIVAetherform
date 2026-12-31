import numpy as np


def overlapping(r, pin, conflicts):
    # Count opposite-facing, supported twins within the *affected*
    # faces. One shared corner alone is not a matching strip.
    from scipy.spatial import cKDTree

    ids = np.intersect1d(np.flatnonzero(r["active"]), conflicts)
    if not len(ids):
        return False
    t = r["t"][ids]
    x = r["x"][t]
    sewn = np.isin(t, pin).sum(1) >= 2
    if not sewn.any():
        return False
    i, j = cKDTree(x.mean(1)).query_pairs(3.0, output_type="ndarray").T
    if not len(i):
        return False
    d = np.linalg.norm(x[i, :, None] - x[j, None, :], axis=-1)
    k = d.argmin(2)
    paired = (d.min(2).max(1) < 3.0) & (np.diff(np.sort(k, 1), axis=1) == 1).all(1)
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    limit = -0.8 * np.linalg.norm(n[i], axis=1) * np.linalg.norm(n[j], axis=1)
    paired &= (n[i] * n[j]).sum(1) < limit
    return bool(np.any(paired & (sewn[i] | sewn[j])))


def alternative(raw, pins, g, cleared, r, data, profile, pin, preserve, protect, uncorrected, order):
    from material_policy import conditions, feasible
    from material_barrier import excess
    from early_sheet import cut_conflicts, sewn_edges, surface, cut, guard_cells

    body = data["b"]
    bad = data.get("invertedCells")
    curved = order["excess"] and len(pin) > len(pins) and not data.get("curved")
    if bad is None and (not curved or excess(cleared, r)["before"] >= order["before"] - 0.1):
        return

    def parents(z):
        return z["parent"][z["source"]]

    affected = parents(g)[bad] if bad is not None else np.empty(0, int)
    if order["excess"]:
        mask = cut_conflicts(g, cleared, r, body, uncorrected, True)
        if mask is not None:
            affected = np.union1d(affected, parents(cleared)[mask])
    if not len(affected):
        return
    rebuild = curved and overlapping(r, pins, affected)
    if not rebuild and bad is None:
        return
    old = conditions(g, r, pin, body)
    if old[0][0] > 0.001:
        # Reserve the same retry for the inverted cells if the original
        # exposure is inherited unchanged from the pre-cut surface.
        if bad is None:
            return
        initial = conditions(cleared, r, pin, body)
        if not np.allclose(initial[0][:2], old[0][:2], atol=0.001, rtol=0):
            return
    local = data
    refined = cleared
    locks = pin
    if rebuild:
        q, locks = sewn_edges(raw, pins, body, r, data.get("skinPatch"), 0.1, curved=True)
        local = dict(data, sewn=locks)
        refined = surface(q, local, r, "guard", paired=True)
    shield = np.isin(parents(refined), affected)
    if bad is not None and not order["excess"]:
        # Split parents already supply a fan around the bad cell. For
        # unsplit ones protect the incident faces sharing its three corners.
        parent = parents(refined)
        single = shield & (np.bincount(parent)[parent] == 1)
        if single.any():
            shield |= np.isin(refined["t"], refined["t"][single]).any(1)
    if protect:
        shield |= guard_cells(refined, 2.5)
    # This retry already protects the precise affected parents and the
    # appropriate incident cells. A second, wider fan can lock distant
    # sewn edges and cause an otherwise valid orientation repair to fail.
    # Other retry paths still need that wider protection.
    domain = local.get("cellDomain")
    if domain is not None and "invalid" in domain:
        local = dict(local, cellDomain={key: value for key, value in domain.items() if key != "invalid"})
    trial = cut(refined, local, r, profile, preserve=preserve, shield=shield)
    new = conditions(trial, r, locks, body)
    order.update(
        curvedBacking=bool(rebuild),
        protectedCells=int(shield.sum()),
        trialContact=float(new[0][2]),
        priorFlags=int(sum(old[0][3:])),
        newFlags=int(sum(new[0][3:])),
    )
    better = new[0][2] < old[0][2] - 0.1 or order["priorFlags"] > order["newFlags"]
    if better and feasible(old, new) and not order["newFlags"]:
        return trial, locks, dict(order, applied=True)
    return g, pin, order
