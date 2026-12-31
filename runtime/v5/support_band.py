import numpy as np
from shell_fit import split
from shell_fit import matched_splits
from shell_fit import unique
from shell_fit import vd
from unbend import length
from unbend import normal
from unbend import dot


def hinge_splits(z, b, body, bn, locked):
    """Resolve a narrow triangle at the bend instead of bisecting it again."""
    x, t = z["x"], z["t"]
    eligible = z["active"] & ~locked & (z["typ"] == 0)
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return z
    tri = x[t[ids]]
    lengths = length(tri - np.roll(tri, -1, axis=1))
    span = lengths.max(1)
    aspect = span**2 / length(normal(tri)).clip(0.0001)
    use = np.flatnonzero((span > 23.0) & (aspect >= 16.0))
    if not len(use):
        return z
    # Choose the foot of the opposite corner on the longest edge. A
    # midpoint leaves two long, thin triangles on a flexing joint.
    local = lengths[use].argmax(1)
    i, j, k = t[ids[use, None], (local[:, None] + np.arange(3)) % 3].T
    at = dot(x[k] - x[i], x[j] - x[i]) / span[use] ** 2
    ok = (at > 0.12) & (at < 0.88) & (abs(at - 0.5) > 0.005)
    if not ok.any():
        return z
    _, alias = unique(x.round(6))
    pins = np.r_[z.get("skinPins", np.empty(0, int)), z.get("slotPins", np.empty(0, int))]
    frozen = np.zeros(len(x), bool)
    frozen[alias[z["sample"][pins][z["sw"][pins] > 1.0e-8]]] = True
    frozen[alias[z["sample"][(z["sw"] > 1.0e-8).sum(1) > 1]]] = True
    ok &= ~(frozen[alias[i]] | frozen[alias[j]])
    if not ok.any():
        return z
    # Require a change of support across the same limb. This excludes
    # a cloth bridge across two legs and incidental changes on the trunk.
    idx = np.flatnonzero(ok)
    d, face, bc, *_ = vd.surface(np.vstack((x[i[idx]], x[j[idx]])), body, bn)
    w = np.einsum("ij,ijk->ik", bc, b["w"][b["t"][face]])
    a, c = np.split(w, 2)
    common = np.zeros(len(a), bool)
    for side in ("_l", "_r"):
        for family in (
            ("j_asi_a_", "j_asi_b_", "j_asi_c_", "iv_daitai_", "ya_daitai_"),
            ("j_ude_", "n_hhiji_", "iv_nitou"),
        ):
            limb = [s.startswith(family) and s.endswith(side) for s in b["names"]]
            common |= (a[:, limb].sum(1) > 0.55) & (c[:, limb].sum(1) > 0.55)
    take = idx[common & (abs(a - c).sum(1) > 0.35) & (d.reshape(2, -1).max(0) < 20.0)]
    if not len(take):
        return z

    def choose(x, a, c, seed, active):
        edge = alias[t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)]
        _, rev = unique(np.sort(edge, axis=1))
        # For a shared edge, give the narrower triangle first choice.
        order = take[np.argsort(-aspect[use[take]], kind="stable")]
        keys, first = np.unique(rev[3 * ids[use[order]] + local[order]], return_index=True)
        sample = order[first]
        fraction = np.full(len(a), 0.5)
        fraction[keys] = np.where(alias[a[keys]] == alias[i[sample]], at[sample], 1.0 - at[sample])
        cut = np.zeros(len(a), bool)
        cut[keys] = True
        cut[rev[~eligible.repeat(3)]] = False
        return cut, fraction

    return split(z, body, bn, 23.0, -1.0e8, select=choose)


def reach_at(names, weights, reach, cuffs):
    # A hinged cuff fixes the distal end. Resolve the bend in a wider
    # sleeve on that side, even if the elbow does not touch the cloth.
    limit = np.full(len(weights), reach, dtype=float)
    if cuffs:
        arm = [
            i
            for i, k in enumerate(names)
            if k.startswith(("j_ude_a_", "n_hhiji_", "n_hkata_", "iv_nitou")) and cuffs.get(k[-1]) == "hinged"
        ]
        limit[weights[:, arm].sum(1) > 0.10] = max(reach, 44.0)
    return limit


def subdivide(
    z,
    b,
    h,
    routes,
    mode="stress",
    reach=24.0,
    minspan=24.0,
    rounds=1,
    report=None,
    *,
    panel=False,
    cuffs=None,
):
    if mode not in ("stress", "dense", "bend", "spring"):
        raise ValueError(mode)
    body = b["x"][b["t"]]
    bn = vd.normals(body)
    rigid = np.zeros(len(h["t"]), bool)
    for rec in routes:
        if rec["kind"] == "rigid-shell":
            rigid[rec["faces"]] = True
    # A three-point sample is an actual interior address from the AF
    # cut. Preserve its supporting triangle. The same holds for
    # authored UV lines where no new 2D address can be resolved.
    keep = z["sample"][(z["sw"] > 1.0e-8).sum(1) > 1]
    uv = h["uv"][h["t"]]
    singular = abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) < 1.0e-12
    if panel and rounds > 0:
        from backing_diagonals import conform

        parent = z["parent"][z["source"]]
        free = z["active"] & (z["typ"] == 0) & (h["kind"][parent] == 1) & ~(singular[parent] | rigid[parent])
        trial = conform(z, free, body, bn)
        if trial is not z:
            if report is not None:
                report.append([len(trial["x"]) - len(z["x"]), len(trial["t"]) - len(z["t"])])
            z = trial

    def skin(x):
        dist, t, bc, _, _, gap = vd.surface(x, body, bn)
        w = np.einsum("ij,ijk->ik", bc, b["w"][b["t"][t]])
        return dist, gap, w

    for _ in range(rounds):
        t = z["t"]
        parent = z["parent"][z["source"]]
        locked = singular[parent] | rigid[parent]
        hanging = h["kind"][parent] == 1
        eligible = z["active"] & ~locked
        if not panel:
            eligible &= ~hanging
        if not np.any(eligible):
            break

        def choose(x, a, c, seed, active):
            _, alias = unique(x.round(6))
            pair = np.sort(alias[t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)], axis=1)
            first, rev = unique(pair)
            if not np.array_equal(pair[first], np.sort(alias[np.c_[a, c]], axis=1)):
                raise ValueError("Unmatched edge map")
            forbidden = np.zeros(len(a), bool)
            forbidden[rev[locked.repeat(3)]] = True
            if len(keep):
                K = len(x) + 1
                ka, kb = np.sort(alias[keep[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)], axis=1).T
                u, v = pair[first].T
                forbidden |= np.isin(u * K + v, ka * K + kb)
            allowed = np.zeros(len(a), bool)
            allowed[rev[(eligible & ~hanging).repeat(3)]] = True
            loose = np.zeros(len(a), bool)
            if panel:
                loose[rev[(eligible & hanging).repeat(3)]] = True
            span = length(x[a] - x[c])
            # One decision per physical edge, shared across both materials
            # at a waist transition. Keep small folds and the original UVs.
            hinge = loose & (span > 55.0)
            use = np.flatnonzero(active & ~forbidden & ((allowed & (span > minspan)) | hinge))
            if not len(use):
                return seed
            A, C = x[a[use]], x[c[use]]
            mid = (A + C) * 0.5
            dist, gap, wm = skin(mid)
            limit = reach_at(b["names"], wm, reach, cuffs)
            take = allowed[use] & (dist < limit) & (gap > -1.5)
            if mode != "dense" and take.any():
                ii = np.flatnonzero(take)
                tip, inv = np.unique(np.c_[a[use[ii]], c[use[ii]]], return_inverse=True)
                da, ga, w = skin(x[tip])
                i, j = inv.reshape(-1, 2).T
                delta = np.linalg.norm(w[i] - w[j], axis=1) * span[use[ii]] * 0.25
                bend = wm[ii] - 0.5 * (w[i] + w[j])
                joint = dict(zip(b["rigNames"], b["bind"][:, :3, 3]))
                roots = np.array([joint[k] for k in b["names"]])
                lever = np.linalg.norm(roots[None] - mid[ii, None], axis=2).clip(15.0, 200.0)
                pressure = np.linalg.norm(lever * bend, axis=1)
                risk = pressure if mode == "bend" else pressure + delta
                if mode == "spring":
                    risk = delta
                consistent = (
                    (da[i] < 2.0 * limit[ii]) & (da[j] < 2.0 * limit[ii]) & (np.minimum(ga[i], ga[j]) > -4.0)
                )
                take[ii] = consistent & (risk > np.maximum(1.2, dist[ii] * 0.28))
            take |= hinge[use] & (dist < 220.0) & (gap > -1.5)
            seed[use[take]] = True
            return matched_splits(x, a, c, seed, active) & ~forbidden

        trial = split(z, body, bn, minspan, -1.0e8, select=choose)
        if trial is z:
            break
        if report is not None:
            report.append([len(trial["x"]) - len(z["x"]), len(trial["t"]) - len(t)])
        z = trial
    if panel and rounds > 0:
        parent = z["parent"][z["source"]]
        trial = hinge_splits(z, b, body, bn, rigid[parent] | singular[parent] | (h["kind"][parent] == 1))
        if trial is not z and report is not None:
            report.append([len(trial["x"]) - len(z["x"]), len(trial["t"]) - len(z["t"])])
        z = trial
    return z
