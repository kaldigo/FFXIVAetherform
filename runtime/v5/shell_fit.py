import numpy as np
from scipy.spatial import cKDTree
from fit import pack
import v4_deformation as vd
from unbend import length


def unique(x):
    _, i, j = np.unique(x, axis=0, return_index=True, return_inverse=True)
    return i, j.ravel()


def matched_splits(x, a, c, cut, active, radius=3.0):
    # Match both endpoints so a crossing edge or a fold sharing only one
    # end cannot propagate a cut into another panel. No vertex is welded.
    use = np.flatnonzero(active)
    src = np.flatnonzero(cut)
    if not len(src):
        return cut
    mid = (x[a] + x[c]) * 0.5
    near = cKDTree(mid[src]).sparse_distance_matrix(cKDTree(mid[use]), radius, output_type="coo_matrix")
    i, j = src[near.row], use[near.col]
    mask = ~cut[j]
    i = i[mask]
    j = j[mask]
    direct = np.maximum(length(x[a[i]] - x[a[j]]), length(x[c[i]] - x[c[j]]))
    opposed = np.maximum(length(x[a[i]] - x[c[j]]), length(x[c[i]] - x[a[j]]))
    result = cut.copy()
    result[j[np.minimum(direct, opposed) <= radius]] = True
    return result


def available_edges(z, weld, a, c, active):
    # A separately saved neighbour owns the same socket. Exclude these
    # edges before pairing a split with its lining, including UV copies.
    # Dropping a driver at emission would invalidate the companion indices.
    if "slotVertex" in z:
        socket = np.zeros(len(weld), bool)
        socket[weld[z["slotVertex"]]] = True
        active &= ~(socket[weld[a]] & socket[weld[c]])
    return active


def split(
    z,
    body,
    bn,
    threshold=15.0,
    padding=1.25,
    paired=False,
    *,
    sewn=None,
    blocked=None,
    relative=False,
    curved=False,
    select=None,
):
    if curved and sewn is None:
        raise ValueError("Curved split requires sewn edge indices")
    # Split *all* incident triangles of an edge, including hidden draws.
    # Position-equivalent UV charts share the decision, not the UV value.
    t = z["t"]
    x = z["x"]
    points, weld = unique(x.round(6))
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    first, rev = unique(np.sort(weld[edges], 1))
    a, c = edges[first].T
    long = length(x[a] - x[c]) > threshold
    support = z.get("outerLength", 0.0)
    if support:
        # Both an edge and a newly exposed diagonal can span the body,
        # even if the original corners are deep in an intentionally
        # cut-out part of the unclothed stock body.
        field = np.zeros(len(points))
        np.maximum.at(field, weld, z["outerSupport"])
        extra = (np.minimum(field[weld[a]], field[weld[c]]) > 0.4) & (length(x[a] - x[c]) > support)
        long |= extra
    if sewn is not None:
        # A chord between fixed garment points can cut across a convex
        # skin surface even when both endpoints have zero signed distance.
        on_skin = np.zeros(len(points), bool)
        on_skin[weld[sewn]] = True
        attached = on_skin[weld[a]] & on_skin[weld[c]]
        if not curved:
            long &= attached
    active = np.zeros(len(a), bool)
    active[rev[z["active"].repeat(3)]] = True
    active = available_edges(z, weld, a, c, active)
    test = np.flatnonzero(long & active)
    if not len(test):
        return z
    mid = (x[a[test]] + x[c[test]]) * 0.5
    d, _, _, _, _, gap = vd.surface(mid, body, bn)
    # Preserve loose fabric and deeply buried closures.
    cut = np.zeros(len(a), bool)
    cut[test] = (gap < padding) & (d < 24.0)
    if support:
        cut[test] &= length(x[a[test]] - x[c[test]]) > threshold
        cut[test] |= extra[test] & (d < z["outerReach"] + 12.0) & (gap < 8.0)
    if sewn is not None:
        limit = np.minimum(10.0, 0.25 * length(x[a[test]] - x[c[test]])) if relative else 5.0
        cut[test] &= d < limit
        if curved:
            # Reserve splits for the band spanning the sewn arcs and for
            # long inward chords that bridge the curved body farther down.
            near = cKDTree(x[sewn]).query(mid)[0] < 42.0
            cut[test] |= near & ~attached[test] & (length(x[a[test]] - x[c[test]]) > 12.0) & (d < 22.0)
    if blocked is not None:
        cut[test] &= cKDTree(blocked).query(mid)[0] > 0.00001
    fraction = None
    if select is not None:
        cut = select(x, a, c, cut, active)
        # A directed split may specify a position on each physical edge.
        # The same fraction must be used by every UV copy in either order.
        if isinstance(cut, tuple):
            cut, fraction = cut
            if (
                curved
                or fraction.shape != cut.shape
                or not ((fraction[cut] > 0.0) & (fraction[cut] < 1.0)).all()
            ):
                raise ValueError("Invalid edge fractions")
    elif paired:
        cut = matched_splits(x, a, c, cut, active)
    cut &= active
    return split_selected(z, edges, rev, cut, fraction=fraction, weld=weld, start=a,
                          attached=attached if curved else None)


def rebind_samples(z, children, order, split, left, right, blend):
    """Carry barycentric source addresses into the child that contains them."""
    sw, sample = z["sw"], z["sample"]
    rows = np.flatnonzero((sw > 1.e-8).sum(1) > 1)
    if not len(rows):
        return z
    # A registered address is a specific triangle in a specific UV chart.
    # Two charts may have exactly coincident model coordinates.
    changed = np.flatnonzero(split[order])
    n = len(z["x"])

    def key(t):
        a, b, c = t.astype(np.int64, copy=False).T
        return (a * n + b) * n + c

    group = key(z["t"][order[changed]])
    idx = np.argsort(group, kind="stable")
    target = key(sample[rows])
    begin = np.searchsorted(group[idx], target)
    count = np.searchsorted(group[idx], target, side="right") - begin
    if not count.any():
        return z
    # Expand each address to its two, three or four possible children.
    which = np.repeat(rows, count)
    where = np.repeat(begin + count - np.cumsum(count), count) + np.arange(len(which))
    triangle = children[changed[idx[where]]]
    # Work on the parent simplex, independent of UV scale and body curvature.
    basis = np.arange(n)
    a = np.r_[basis, left][triangle]
    b = np.r_[basis, right][triangle]
    alpha = np.r_[np.zeros(n), blend][triangle, None]
    old = sample[which, None, :]
    cell = (a[..., None] == old) * (1. - alpha) + (b[..., None] == old) * alpha
    weights = np.linalg.solve(cell.transpose(0, 2, 1), sw[which, :, None])[:, :, 0]
    inside = weights.min(1) >= -1.e-7
    # A point on the new edge belongs to both children. Keep one address
    # deterministically, with zero support across the edge.
    dest, first = np.unique(which[inside], return_index=True)
    if len(dest) != np.count_nonzero(count):
        raise ValueError("A split lost a source address")
    s = sample.copy()
    w = sw.copy()
    s[dest] = triangle[inside][first]
    updated = weights[inside][first].clip(0., 1.)
    w[dest] = updated / updated.sum(1, keepdims=True)
    return dict(z, sample=s, sw=w)


def split_selected(z, edges, rev, cut, *, fraction=None, weld=None, start=None, attached=None, rebind=False):
    """Emit a chosen set of physical edges in all of their material charts."""
    x, t, w = z["x"], z["t"], z["w"]
    selected = cut[rev]
    if not selected.any():
        return z
    k, idx = unique(np.sort(edges[selected], 1))
    u, v = edges[selected][k].T
    if fraction is None:

        def blend(field):
            return (field[u] + field[v]) * 0.5

        weights = pack(w[u].astype(float) + w[v])
    else:
        keys = rev[selected][k]
        forward = weld[u] == weld[start[keys]]
        left, right = np.where(forward, u, v), np.where(forward, v, u)

        def blend(field):
            f = fraction[keys] if field.ndim == 1 else fraction[keys, None]
            return (1.0 - f) * field[left] + f * field[right]

        weights = pack(blend(w))
    inserted = blend(x)
    mid = np.full(len(edges), -1, int)
    mid[selected] = idx + len(x)
    if attached is not None:
        fixed = attached[rev[selected][k]]
        if not fixed.any():
            return z
        z = dict(z, arcEdges=(u, v, fixed))
    mid = mid.reshape(-1, 3)
    parts = []
    parent = []
    code = (mid >= 0) @ np.array([1, 2, 4])
    for m in range(8):
        sel = np.flatnonzero(code == m)
        if not len(sel):
            continue
        off = [0, 0, 1, 0, 2, 2, 1, 0][m]
        a, b, c = np.roll(t[sel], -off, axis=1).T
        ab, bc, ca = np.roll(mid[sel], -off, axis=1).T
        if m == 0:
            cells = [(a, b, c)]
        elif m in (1, 2, 4):
            cells = [(a, ab, c), (ab, b, c)]
        elif m == 7:
            cells = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        else:
            # Two edges cut. Use the shorter of the quad diagonals.
            p = np.vstack([x, inserted])
            k = length(p[a] - p[bc]) <= length(p[ab] - p[c])
            cells = [(ab, b, bc), (a, ab, np.where(k, bc, c)), (np.where(k, a, ab), bc, c)]
        parts.extend([np.column_stack(j) for j in cells])
        parent.extend([sel] * len(cells))
    order = np.concatenate(parent)
    nt = np.vstack(parts)
    assert nt.min() >= 0
    if rebind:
        if fraction is None:
            left, right = u, v
            factor = np.full(len(left), 0.5)
        else:
            factor = fraction[keys]
        z = rebind_samples(z, nt, order, code != 0, left, right, factor)
    if "clearanceOffset" in z:
        depth = z["clearanceOffset"]
        z = dict(z, clearanceOffset=np.r_[depth, blend(depth)])
    if "sourceSurface" in z:
        raw = z["sourceSurface"]
        z = dict(z, sourceSurface=np.vstack([raw, blend(raw)]))
    if "outerSupport" in z:
        field = z["outerSupport"]
        z = dict(z, outerSupport=np.r_[field, blend(field)])
    if "waistDelta" in z:
        field = z["waistDelta"]
        z = dict(z, waistDelta=np.vstack((field, blend(field))))
    return dict(
        z,
        x=np.vstack([x, inserted]),
        w=np.vstack([w, weights]),
        uv=np.vstack([z["uv"], blend(z["uv"])]),
        t=nt,
        **{k: z[k][order] for k in ("typ", "source", "active")},
    )
