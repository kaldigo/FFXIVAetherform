import numpy as np
from shell_fit import unique
from unbend import length
from fit import pack


def edges(t):
    return np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)


def border(t):
    edge, n = np.unique(edges(t), axis=0, return_counts=True)
    return edge[n == 1]


def inside(uv, points, edges):
    # A candidate must lie on the segment in 2D. The caller also checks
    # orientation in 3D and rejects ambiguous coincident islands.
    left = uv[edges[:, 0]]
    stride = uv[edges[:, 1]] - left
    sq = (stride * stride).sum(1)
    out = []
    for v in points:
        u = uv[v] - left
        a = (u * stride).sum(1) / sq.clip(1.0e-18)
        diff = length(u - stride * a[:, None])
        out.append((a, (a >= -1.0e-6) & (a <= 1.0 + 1.0e-6) & (diff < 1.0e-7) & (sq > 1.0e-14)))
    return out


def splice(original, remove, result, added):
    source = original["t"]
    left, right = source[remove], source[~remove]
    x = result["x"]
    uv = result["uv"]
    w = result["w"]
    shared = np.intersect1d(left, right)
    _, alias = unique(original["x"].round(6))
    if len(np.setdiff1d(np.intersect1d(alias[left], alias[right]), alias[shared])):
        return
    if not len(shared):
        return result
    boundary = border(left)
    old_edges = boundary[np.isin(boundary, shared).all(1)]
    other = border(right)
    n = len(x)
    integer = lambda edge: edge[:, 0].astype(np.int64) * n + edge[:, 1]
    old_edges = old_edges[np.isin(integer(old_edges), integer(other))]
    if not len(old_edges) or len(np.setdiff1d(shared, old_edges)):
        return
    fresh = border(added)
    # Corner aliases and interior edge points are handled separately.
    # No old seam point may be left as a T junction on the new patch.
    dest = np.arange(n)
    split = {}
    new_border = np.unique(fresh)
    for v, (a, valid) in zip(shared, inside(uv, shared, fresh)):
        if not valid.any():
            return
        sel = np.flatnonzero(valid)
        pred = x[fresh[sel, 0]] * (1.0 - a[sel, None]) + x[fresh[sel, 1]] * a[sel, None]
        distance = length(pred - x[v])
        if distance.min() > 10.0:
            return
        index = sel[distance.argmin()]
        i, j = fresh[index]
        if length((uv[[i, j]] - uv[v])).min() < 1.0e-7:
            dest[v] = i if a[index] < 0.5 else j
        else:
            k = a[index]
            x[v] = (1.0 - k) * x[i] + k * x[j]
            if "waistDelta" in result:
                delta = result["waistDelta"]
                delta[v] = (1.0 - k) * delta[i] + k * delta[j]
            w[v] = pack((w[[i]] * (1.0 - k) + w[[j]] * k))
            split.setdefault((i, j), []).append((k, v))
    # A material seam can have several vertex indices at a single point.
    # Keep independent chart addresses, but carry every copy with the
    # same driver. Never move a pinned corner on a neighbouring chart.
    locked = np.r_[original["skinPins"], original.get("slotPins", np.empty(0, int))]
    anchors = original["sample"][locked][original["sw"][locked] > 1.0e-7]
    reps, idx, rev = np.unique(alias[shared], return_index=True, return_inverse=True)
    if np.intersect1d(reps, alias[anchors]).size:
        return
    chosen = dest[shared[idx]]
    if length(x[dest[shared]] - x[chosen[rev.ravel()]]).max() > 0.000001:
        return
    if not np.array_equal(w[dest[shared]], w[chosen[rev.ravel()]]):
        return
    retain = np.flatnonzero(np.isin(alias, reps))
    movement = chosen[np.searchsorted(reps, alias[retain])]
    x[retain] = x[movement]
    w[retain] = w[movement]
    if "waistDelta" in result:
        result["waistDelta"][retain] = result["waistDelta"][movement]
    # Add all newly sampled driver points to the retained boundary.
    # Require the two chains to agree after this insertion.
    for v, (a, valid) in zip(new_border, inside(uv, new_border, old_edges)):
        sel = np.flatnonzero(valid)
        if not len(sel) or v in dest[shared]:
            continue
        pred = x[dest[old_edges[sel, 0]]] * (1.0 - a[sel, None]) + x[dest[old_edges[sel, 1]]] * a[sel, None]
        d = length(pred - x[v])
        if d.min() > 10.0:
            continue
        k = sel[d.argmin()]
        if a[k] <= 1.0e-6 or a[k] >= 1.0 - 1.0e-6:
            return
        split.setdefault(tuple(old_edges[k]), []).append((a[k], v))

    def chain(i, j):
        nodes = [v for k, v in sorted(split.get((min(i, j), max(i, j)), ()))]
        return [i] + (nodes if i < j else nodes[::-1]) + [j]

    def subedges(edges):
        segments = set()
        for i, j in edges:
            nodes = chain(i, j)
            for a, b in zip(nodes, nodes[1:]):
                segments.add(tuple(sorted([dest[a], dest[b]])))
        return segments

    if not subedges(old_edges) <= subedges(fresh):
        return
    faces = []
    owner = []
    for i, tri in enumerate(result["t"]):
        todo = [tri]
        while todo:
            t = todo.pop()
            for j in range(3):
                a, b, c = t[j], t[(j + 1) % 3], t[(j + 2) % 3]
                if (min(a, b), max(a, b)) not in split:
                    continue
                cut = chain(a, b)
                todo.extend([(s, e, c) for s, e in zip(cut, cut[1:])])
                break
            else:
                faces.append(t)
                owner.append(i)
    t = dest[np.asarray(faces)]
    if (np.diff(np.sort(t, axis=1), axis=1) == 0).any():
        return
    return dict(
        result,
        t=t,
        sample=dest[result["sample"]],
        **{k: result[k][owner] for k in ("source", "typ", "active")},
    )
