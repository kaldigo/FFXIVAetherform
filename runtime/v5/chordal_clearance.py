import numpy as np
from shell_fit import vd
from shell_fit import unique
from shell_fit import split_selected
from unbend import normal
from unbend import unit
from unbend import dot
from unbend import length
from unbend import matrices
from free_response import pack
from material_barrier import contacts


def cell_edges(alias, registered, a, c):
    """The address protects one physical triangle, including all UV copies."""
    if not len(registered):
        return np.zeros(len(a), bool)
    cells = alias[registered]

    def key(i, j):
        return np.minimum(i, j) * np.int64(len(alias) + 1) + np.maximum(i, j)

    return np.isin(key(alias[a], alias[c]), key(cells, np.roll(cells, -1, axis=1)))


def contour(
    g, ref, pin, h, b, routes, report, margin=1.0, *,
    residual=False, ground=None, refine_seams=True, preserve_contacts=False,
):
    """Keep the original attachment positions, even at a two-sided UV seam."""
    x = g["x"]
    t = g["t"]
    active = g["active"]
    first, alias = unique(x.round(6))

    def group(indices):
        mask = np.zeros(len(first), bool)
        mask[alias[indices]] = True
        return mask[alias]

    sewn = group(g["sample"][pin][g["sw"][pin] > 1.0e-8])
    root = g["parent"][g["source"]]
    singular = h["uv"][h["t"]]
    hold = abs(np.linalg.det(singular[:, 1:] - singular[:, :1])) < 1.0e-12
    for layer in routes:
        if layer["kind"] == "rigid-shell":
            hold[layer["faces"]] = True
    registered = g["sample"][(g["sw"] > 1.0e-8).sum(1) > 1]
    rigid = group(t[hold[root] & active].ravel())
    if ground is not None:
        rigid |= x[:, 1] < ground
    protected = group(registered.ravel()) | rigid
    body = b["x"][b["t"]]
    bn = vd.normals(body)
    dist, _, _, _, axes, gap = vd.surface(x, body, bn)
    facing = dot(unit(normal(x[t])), axes[t].mean(1))
    outside = active & (facing > 0.48)
    close = (gap >= -4.5) & (gap < 4.0) & (dist < 6.0)
    # A reversed draw on the same corners represents the other side of
    # this sheet. Ignore it only if the outward draw is also active.
    _, face = unique(np.sort(alias[t], axis=1))
    back = (facing < -0.15) & np.isin(face, face[outside])
    band = outside & sewn[t].any(1) & (close[t].sum(1) >= 2)
    near = group(t[band].ravel())
    orig = np.zeros_like(x)
    # Correct a sagging free point beside a sewn edge. Deliberately
    # concealed layers and corners of registered cuts are frozen.
    mask = near & (gap < 0.0)
    if refine_seams:
        supported = group(t[outside & (close[t].sum(1) >= 2)].ravel())
        mask |= (near & (gap < 0.45)) | (supported & (gap < -0.025))
    mask &= ~sewn & ~protected & close
    if residual:
        mask[:] = False
    orig[mask] = axes[mask] * np.minimum(4.0, margin - gap[mask])[:, None]
    orig = orig[first][alias]
    ends = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edge, rev = unique(np.sort(alias[ends], axis=1))
    a, c = ends[edge].T

    def touches(mask):
        return np.bincount(rev, weights=mask.repeat(3), minlength=len(a)) > 0

    # All corners of a registered face stay fixed. A different edge
    # sharing that corner can still bulge through a rounded skin patch.
    allowed = ~(rigid[a] | rigid[c] | touches(active & ~back & (facing < 0.15)))
    pinned = protected[a] | protected[c]
    allowed &= ~cell_edges(alias, registered, a, c)
    if "slotVertex" in g:
        stations = np.isin(alias, alias[g["slotVertex"]])
        allowed &= ~(stations[a] & stations[c])
    width = length(x[a] - x[c])
    anchor = (sewn[a] & sewn[c]) | ((sewn[a] | sewn[c]) & close[a] & close[c] & (width > 14.0))
    take = touches(band) & anchor & (width > 8.0)
    short = refine_seams & touches(band) & (sewn[a] | sewn[c]) & (width > 1.5) & ~take
    # A free end can already be clear by several mm while the chord
    # enters the body just beside the sewn end. Test that end explicitly.
    check = allowed & touches(outside) & (sewn[a] ^ sewn[c]) & (width > 2.0)
    check &= (np.maximum(dist[a], dist[c]) < 18.0) & (np.minimum(gap[a], gap[c]) > -0.1)
    rise = np.zeros(len(a))
    fraction = np.full(len(a), 0.5)
    if refine_seams and check.any():
        anchor = np.where(sewn[a], a, c)[check]
        free = np.where(sewn[a], c, a)[check]
        # A fixed fraction misses a narrow lip on a long span. Sample the
        # first two mm, staying near the attachment on short spans too.
        frac = np.minimum(0.16, 2.0 / width[check])
        sample = x[anchor] + frac[:, None] * (x[free] + orig[free] - x[anchor])
        _, _, _, _, ax, sg = vd.surface(sample, body, bn)
        # Halfway cuts contribute twice the fractional distance here.
        # If that would lift the middle over 1.5 mm, cut at the lip
        # instead. A distant clear midpoint should not become a bump.
        rise[check] = np.where(
            (sg < 0.025) & (dot(ax, axes[anchor]) > 0.65),
            (0.08 - sg) / (2.0 * frac), 0.0,
        )
        # A broad curve can be buried near the anchor *and* farther
        # along. Keep its central support unless the chord clears again
        # within the next sample interval.
        local = rise[check] > 1.5
        if local.any():
            ahead = 2.0 * sample[local] - x[anchor[local]]
            _, _, _, _, ahead_axis, ahead_gap = vd.surface(ahead, body, bn)
            local[local] = (ahead_gap > 0.2) & (dot(ahead_axis, ax[local]) > 0.65)
            fraction[np.flatnonzero(check)[local]] = np.where(sewn[a[check]], frac, 1.0 - frac)[local]
            np.minimum(rise, 1.5, out=rise)
        take |= rise > 0
    # Long edges across a rounded hip can span an entire row of the
    # fitting body, even when both endpoints have ample clearance.
    # A new diagonal can be short but still cut through the inside of
    # the curve. Only the first pass needs a length proxy for risk.
    # In the residual check require clear corners and a buried midpoint.
    clear = np.minimum(gap[a], gap[c]) > 0.025
    candidate = (width > 29.0) | (residual & clear & (width > 8.0))
    broad = touches(outside) & candidate & (np.maximum(dist[a], dist[c]) < 21.0)
    conventional = dot(axes[a], axes[c]) > 0.12
    # A convex span can pass through a whole bulge even if both ends
    # are well outside and the endpoint normals differ by over 90°.
    # Require an outward midpoint on the same surface in that case.
    curved = clear & (width > 29.0)
    broad &= (np.minimum(gap[a], gap[c]) > -1.0) & (conventional | curved)
    options = allowed & (take | short | (broad & ~pinned))
    ids = np.flatnonzero(options)
    use = np.zeros(len(a), bool)
    if len(ids):
        l, r = a[ids], c[ids]
        f = fraction[ids, None]
        offset = (1.0 - f) * orig[l] + f * orig[r]
        mid = (1.0 - f) * x[l] + f * x[r] + offset
        d, fi, bc, _, n, sg = vd.surface(mid, body, bn)
        average = 0.5 * (gap[l] + gap[r])
        goal = np.where(broad[ids], np.maximum(margin, np.minimum(average, 4.5)), margin)
        small = short[ids] & ~broad[ids]
        goal[small] = np.minimum(margin, 0.06 * width[ids[small]])
        seam = refine_seams & sewn[l] & sewn[r]
        goal[seam] = np.minimum(goal[seam], np.clip(0.040 * width[ids[seam]], 0.15, 0.8))
        goal = np.maximum(goal, sg + rise[ids])
        goal[fraction[ids] != 0.5] = min(0.2, margin)
        common = (sg < goal - 0.025) & (dot(n, axes[l] + axes[r]) > 0.6)
        ok = common & (d < 7.0) & (sg >= -5.0) & (take[ids] | conventional[ids])
        # These tests are local to the fitted garment and fitting surface.
        # A second limb or a facing return cannot pull a free edge through.
        rounded = curved[ids] & broad[ids] & ~pinned[ids] & (sg < 0.0)
        rounded &= np.minimum(dot(n, axes[l]), dot(n, axes[r])) > 0.45
        rounded &= (goal - sg <= np.minimum(16.0, width[ids] * 0.20)) & (d <= 16.0)
        ok |= rounded
        ok &= ~small | (sg < 0.2) | (rise[ids] > 0)
        ok &= ~pinned[ids] | (sg < 0.0)
        # Moving a free endpoint or cutting an adjacent edge can reveal
        # another chord through the hip. Limit refinement to actual
        # penetration, keeping clear edges at their existing density.
        if residual:
            ok &= (sg < 0.0) | (rise[ids] > 0)
        use[ids] = ok
    if preserve_contacts and use.any():
        # Cutting an edge adjacent to an existing cloth crossing can
        # lengthen that crossing even after withdrawing the new vertex.
        # Leave its fan intact so it cannot veto a distant seam repair.
        left, right, _ = contacts(x[t[active]])
        if len(left):
            involved = group(t[active][np.r_[left, right]].ravel())
            use &= ~(involved[a] | involved[c])
    if not use.any() and not orig.any():
        return g

    # These edges already passed the socket and visibility checks. Reusing
    # the physical edge table also works when *every* span is under 8 mm.
    cuts = fraction if np.any(use & (fraction != 0.5)) else None
    z = split_selected(g, ends, rev, use, fraction=cuts, weld=alias, start=a) if use.any() else g
    delta = np.zeros_like(z["x"])
    delta[: len(x)] = orig
    wi = z["w"].copy()
    if z is not g:
        # Keep UV aliases distinct and use the same position and support
        # across a material split, even when the source indices differ.
        ei = rev[use[rev]]
        use_idx = unique(np.sort(ends[use[rev]], axis=1))[0]
        j = np.searchsorted(ids, ei[use_idx])
        if len(x) + len(j) != len(wi):
            raise ValueError("Lost split corners")
        step = np.clip(goal[j] - sg[j], 0.0, np.where(rounded[j], 16.0, 6.0))
        delta[len(x) :] = n[j] * step[:, None] + offset[j]
        col = [list(g["names"]).index(k) for k in b["names"]]
        weights = np.einsum("ij,ijk->ik", bc[j], b["w"][b["t"][fi[j]]])
        wi[len(x) :] = 0
        wi[len(x) :, col] = pack(weights)
    # Resolve only the affected fan. If the new curve would break a seam
    # or contact another layer, its local support stays on the old plane.
    i = z["t"][z["active"]]
    _, keys = unique(z["x"].round(6))
    movable = length(delta) > 1.0e-7
    # Withdrawing a blocked vertex can expose the next fan along the
    # seam. Each unsuccessful check permanently removes at least one
    # candidate. Always verify the surviving set after a withdrawal.
    while movable.any():
        out = dict(z, x=z["x"] + delta, w=wi)
        hit, jj, _ = contacts(out["x"][i])
        flags = matrices(out, ref, pin)[6][: len(z["t"])]
        bad = np.r_[i[hit].ravel(), i[jj].ravel(), z["t"][flags].ravel()]
        blocked = movable & np.isin(keys, keys[bad])
        if not blocked.any():
            break
        delta[blocked] = 0.0
        wi[blocked] = z["w"][blocked]
        movable[blocked] = False
    else:
        return g
    if report is not None:
        report["subdivided"] = len(wi) - len(x)
        report["retained"] = int(movable[len(x) :].sum())
        report["shifted"] = int(movable[: len(x)].sum())
    return out


def apply(g, ref, pin, h, b, routes, order, *, ground=None, refine_seams=True):
    from material_policy import conditions, feasible

    report = {}
    trial = contour(g, ref, pin, h, b, routes, report, ground=ground, refine_seams=refine_seams)
    if trial is g:
        return g
    # A local contact rejection cannot detect the reversal of a layer
    # sampled on the original garment. Verify those original addresses
    # and the full fitting surface before accepting the new chords.
    before = conditions(g, ref, pin, b)
    if report["shifted"] or report["retained"]:
        detail = {}
        refined = contour(
            trial, ref, pin, h, b, routes, detail, residual=True, ground=ground, refine_seams=refine_seams
        )
        if refined is not trial:
            detail["applied"] = bool(feasible(before, conditions(refined, ref, pin, b)))
            report["diagonals"] = detail
            if detail["applied"]:
                order["curvedSpan"] = dict(report, applied=True)
                return refined
    after = conditions(trial, ref, pin, b)
    ok = feasible(before, after)
    if not ok and after[0][2] > before[0][2] + 0.001 and before[0][2] > 0.0:
        # Only reconsider a rejected cut. Protecting contacts by default
        # also suppresses working clearance on close waistbands.
        limited = {}
        local = contour(
            g, ref, pin, h, b, routes, limited, ground=ground,
            refine_seams=refine_seams, preserve_contacts=True,
        )
        if local is not g and limited["subdivided"] < report["subdivided"]:
            if feasible(before, conditions(local, ref, pin, b)):
                order["curvedSpan"] = dict(limited, applied=True, preservedContacts=True)
                return local
    order["curvedSpan"] = dict(report, applied=bool(ok))
    return trial if ok else g
