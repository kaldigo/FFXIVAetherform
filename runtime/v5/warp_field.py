import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import eye
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from shell_fit import unique
from continuous import corners
from unbend import length
from fit import pack


def graph(points, t):
    # A short spatial stencil keeps folds of the same garment together
    # even when lining and face have different UVs and sampling densities.
    d, j = cKDTree(points).query(points, k=min(len(points), 11), distance_upper_bound=30.0)
    mask = (d < 30.0) & (d > 0)
    links = np.c_[np.where(mask)[0], j[mask]]
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    raw = np.sort(np.vstack((links, edges)), 1)
    a, b = raw[unique(raw)[0]].T
    size = length(points[a] - points[b])
    # Normalize subdivision density. Bound contrast on very short edges.
    w = 1.0 / (size**2 + 0.18)
    n = len(points)
    return coo_matrix((np.r_[w, w, -w, -w], (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(n, n)).tocsc()


def solve(z, h, r, pin, stiff=12.0, smoothing=9.0, tie=0.0, seams=False, bind_radius=8.0, pinned_only=False, *, ground=None):
    q = dict(corners(z, h), active=r["active"])
    live = np.unique(r["t"])
    X = r["x"]
    first, inv = unique(X[live].round(4))
    if seams:
        from edge_lock import groups
        from independent_repairs import material_pairs

        # Native UV duplicates can straddle the rounding grid. Resolve
        # actual shared edges, including the converted race coordinates,
        # before building the graph, splitting or emitting any weights.
        prev = np.full(len(X), -1, int)
        prev[live] = inv
        rows = material_pairs(r)
        if "chartAliases" in r:
            rows = np.hstack((rows, r["chartAliases"]))
        i, j = prev[rows]
        assert (i >= 0).all() and (j >= 0).all()
        different = i != j
        if different.any():
            alias = groups(np.c_[i[different], j[different]], len(first))
            first = first[np.unique(alias, return_index=True)[1]]
            inv = alias[inv]
    idx = live[first]
    rev = np.zeros(len(X), int)
    rev[live] = inv
    p = X[idx]
    y = q["x"][idx]
    w = q["w"][idx] / 255.0
    f = rev[pin]
    fixed = np.zeros(len(p), bool)
    fixed[f] = True
    mobile = np.flatnonzero(~fixed)
    if not len(mobile):
        return q
    L = graph(p, rev[r["t"]])
    if tie:
        from material_stencil import stencil

        L += tie * stencil(p, rev[r["t"]], radius=bind_radius, fixed=fixed if pinned_only else None)

    # Interpolate the displacement rather than the surface, avoiding shrinkage.
    def extend(src, anchors, k):
        v = src.copy()
        v[f] = anchors
        A = (eye(len(p), format="csc") + k * k * L)[mobile][:, mobile]
        v[mobile] -= splu(A).solve((k * k * L @ v)[mobile])
        return v

    Y = q["x"].copy()
    W = q["w"].copy()
    shift = extend(y - p, q["x"][pin] - X[pin], stiff)
    if ground is not None:
        contact = (y[:, 1] < ground) & ~fixed
        shift[contact] = y[contact] - p[contact]
    Y[live] = (p + shift)[inv]
    field = extend(w, q["w"][pin] / 255.0, smoothing)
    W[live] = pack(field.clip(0.0, 1.0))[inv]
    return dict(q, x=Y, w=W)


def inflate(
    q, pin, b, threshold=40.0, radius=28.0, margin=1.7, tie=0.0, adaptive=False, reference=None, paired=False,
    *, ground=None, preserve_contacts=False, closure=None, front=False,
):
    from shell_fit import split, vd
    from unbend import dot

    body = b["x"][b["t"]]
    bn = vd.normals(body)
    if adaptive:
        import scoring

        T = q["t"][q["active"]]
        if scoring.measure(q["x"][T], body, 0.5)[0] == 0.0:
            return q
    # The protected retry reuses the finished topology. Splitting a
    # crossed face can change its measured penetration even with every
    # old vertex fixed, and invalidate an otherwise safe correction.
    original = q
    passes = 3 if q.get("outerLength", 0.0) else 2
    for turn in range(0 if preserve_contacts else passes):
        trial = split(q, body, bn, np.inf if turn == 2 else threshold, 2.5, paired=paired)
        if trial is q:
            break
        q = trial
    idx, inv = unique(q["x"].round(6))
    x = q["x"][idx]
    n = len(x)
    T = inv[q["t"][q["active"]]]
    lock = np.zeros(n, bool)
    lock[inv[q["sample"][pin][q["sw"][pin] > 0.0000001]]] = True
    if preserve_contacts:
        # Keep an unrelated intersection at its original positions so
        # pressure can spread to the rest of the exposed panel.
        from material_barrier import contacts

        left, right, _ = contacts(x[T])
        affected = T[np.r_[left, right]]
        lock[affected] = True
    if ground is not None:
        lock |= x[:, 1] < ground
    mobile = np.setdiff1d(np.unique(T), np.where(lock)[0])
    if len(mobile) == 0:
        return q
    # Piecewise linear material cells retain their original gap through the
    # graph. Apply a single continuous field even across disconnected panels.
    L = graph(x, T)
    if tie:
        from material_stencil import stencil

        L += tie * stencil(x, T)
    P = (eye(n, format="csc") + radius**2 * L)[mobile][:, mobile]
    edges = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    edges = edges[unique(edges)[0]]
    a, c = edges.T
    edges = edges[length(x[a] - x[c]) > 6.0]
    tri = T[length(x[T] - x[np.roll(T, -1, 1)]).max(1) > 10.0]
    inc = np.arange(n)
    samples = np.vstack([np.repeat(inc[:, None], 3, 1)] + [np.c_[edges, edges[:, 0]]] * 3 + [tri] * 4)
    coeff = np.vstack(
        [np.tile([1.0, 0.0, 0.0], (n, 1))]
        + [np.tile([k, 1.0 - k, 0], (len(edges), 1)) for k in (0.25, 0.5, 0.75)]
        + [
            np.tile(v, (len(tri), 1))
            for v in ([1 / 3] * 3, [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6])
        ]
    )
    M = coo_matrix(
        (coeff.ravel(), (np.arange(len(samples)).repeat(3), samples.ravel())), shape=(len(samples), n)
    ).tocsr()
    M.eliminate_zeros()
    reserve = 0.0
    if "clearanceOffset" in q:
        offset = np.zeros(n)
        np.minimum.at(offset, inv, q["clearanceOffset"])
        reserve = M @ offset
        if "sourceSurface" in q:
            from source_clearance import sampled

            reserve = sampled(M, q["sourceSurface"][idx], q["sourceBody"], reserve)
    maximum = 18.0
    if "outerSupport" in q:
        covered = np.zeros(n)
        np.maximum.at(covered, inv, q["outerSupport"])
        weight = np.clip((M @ covered - 0.24) / 0.62, 0.0, 1.0)
        reserve = reserve * (1.0 - weight)
        maximum = 18.0 + (q.get("outerReach", 18.0) - 18.0) * weight
    L = M[:, mobile]
    gain = np.asarray(L.sum(1)).ravel()
    y = x.copy()
    local = None
    if reference is not None:
        from winding_barrier import barrier

        limit = barrier(q, reference, inv, x)
    axis = q.get("outerAxis", 0.0)
    if axis and np.any(weight):
        from panel_exit import normals, correction

        outward = M @ normals(q, x, T, graph(x, T), covered, axis)
    else:
        axis = 0.0
    for it in range(6 if axis else 5):
        probe = M @ y
        depth, face, bc, hit, ns, g = vd.surface(probe, body, bn)
        # Edges and face interiors can be parallel to the skin. Smooth
        # the direction by the actual point-to-surface separation there.
        deficit = gain * margin - g + reserve
        if axis:
            loc, direct, dist = correction(probe, depth, g, outward, weight, body, q["outerReach"])
            ns = ns.copy()
            ns[loc] = direct
            deficit[loc] += weight[loc] * (dist + g[loc])
        take = (deficit > 0.025) & (depth < maximum) & (gain > 0.1)
        if it >= 5:
            take &= weight > 0.05
        if not take.any():
            break
        if it == 0 and closure is not None and reference is not None:
            from source_clearance import interior_samples, relief

            faces, linked = closure
            inside = interior_samples(q, T, M, faces)
            if (inside & take).any():
                tied = q["sample"][linked][q["sw"][linked] > 1.0e-7]
                links = x[np.unique(inv[tied])]
                local = relief(x[mobile], probe, inside, links, depth, g, margin, radius, maximum, b, front)
                if local is not None:
                    sheet = y.copy()
        E = L[take]
        rhs = deficit[take].clip(max=8.0)[:, None] * ns[take]
        if axis:
            rhs = np.minimum(deficit[take], 8.0 + weight[take] * 6.0)[:, None] * ns[take]
        # Penalize differential movement most on narrow gaps. Iterations
        # on active constraints make unsampled faces follow their neighbours.
        step = 4.0 * 2**it
        factor = splu(P + step * (E.T @ E))
        shift = factor.solve(step * (E.T @ rhs))
        if local is not None:
            # Resolve the two loads with the same contact matrix. The
            # ordinary field carries pressure to remote parts of the mesh.
            # Here a closure-only contact holds its ARAP offset instead
            # of driving a radial expansion of the entire outer panel.
            rhs[inside[take]] = 0.0
            outer = factor.solve(step * (E.T @ rhs))
            sheet[mobile] += limit(sheet, mobile, shift + local * (outer - shift))
        y[mobile] += shift if reference is None else limit(y, mobile, shift)
    if local is not None:
        from source_clearance import retains_clearance
        from waist_panel import MIN_SIDE_GAIN, side_gain, connected_shift

        # Discard any nearby, disconnected material before measuring the
        # outside. Only the original waist panel can request this change.
        parent = q["parent"][q["source"][q["active"]]]
        difference = np.zeros_like(y)
        difference[mobile] = np.where(local > 0.0, sheet[mobile] - y[mobile], 0.0)
        delta = connected_shift(T, difference, np.isin(parent, faces))
        if front:
            from waist_panel import blend_load

            delta = blend_load(T, y, delta)
        if delta.any():
            initial = original["x"][original["t"][original["active"]]]
            trial = y + delta
            benefit = side_gain(initial, y[T], trial[T], b)
            if benefit >= MIN_SIDE_GAIN and retains_clearance(
                M, inside, body, bn, gain * margin + reserve, y, trial
            ):
                # Keep the original array, not a subtraction from the trial.
                # Its exact coordinates determine weld order and contact rows.
                return dict(q, x=y[inv], waistDelta=delta[inv], waistGain=benefit)
    return dict(q, x=y[inv])
