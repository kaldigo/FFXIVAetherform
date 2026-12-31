import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import eye
from scipy.sparse.linalg import splu
from slot_curve import welded
from slot_curve import source_curves
from slot_curve import itinerary
from fit import pack


def knots(points):
    h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return h / max(h[-1], 1.0e-9)


def assignment(x, y):
    a = knots(x)
    b = knots(y)
    # Tie any extra inlay vertex to a distinct station on this AF arc.
    # Endpoints cannot slide into a neighbouring source segment.
    index = [0]
    for j in range(1, len(a) - 1):
        lo = index[-1] + 1
        hi = len(b) - (len(a) - j - 1)
        index.append(lo + int(np.argmin(abs(b[lo:hi] - a[j]))))
    return np.array(index + [len(b) - 1])


def instructions(z, r, b, slot):
    from slot_curve import EXTENDED

    curves = source_curves(r, slot)
    if not curves:
        return {}, {}, []
    if "cutStart" in b:
        curves = [
            (kind, i, a, c, path + b["cutStart"] if kind in EXTENDED else path)
            for kind, i, a, c, path in curves
        ]
    paths = itinerary(z, r, curves)
    weld = welded(z["x"])
    keys = {}
    segments = {}
    for kind, src, path, chain, status in paths:
        if status != "ok":
            continue
        where = assignment(z["x"][chain], b["x"][path])
        for corner, target in zip(chain, path[where]):
            prev = keys.setdefault(corner, target)
            if prev != target:
                raise ValueError("Ambiguous AF slot pin")
        for a, c, i, j in zip(chain, chain[1:], where, where[1:]):
            segments[a, c] = path[i : j + 1]
            segments[c, a] = path[i : j + 1][::-1]
    if not keys:
        return {}, {}, paths
    pins = {j: keys[i] for j, i in enumerate(weld) if i in keys}
    edges = z["t"][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    near = np.isin(edges, list(pins)).all(1)
    cuts = {}
    for u, v in np.unique(np.sort(edges[near], axis=1), axis=0):
        path = segments.get((weld[u], weld[v]))
        if path is not None and len(path) > 2:
            cuts[u, v] = path
    return pins, cuts, paths


def compensate(z, pins, b, radius):
    from warp_field import graph
    from shell_fit import unique

    first, g = unique(z["x"].round(6))
    Y = z["x"][first]
    P = np.array(list(pins), int)
    hard = np.zeros(len(Y), bool)
    keep = z["skinPins"]
    live = z["sample"][keep][z["sw"][keep] > 1.0e-7]
    hard[g[live]] = True
    target = b["x"][list(pins.values())]
    # An endpoint shared by skin and cloth must also move to this station.
    # The native exporter consumes that very endpoint as a skin attachment.
    # Verify the moved joins again after the skin is actually re-cut.
    joined = int(hard[g[P]].sum())
    delta = np.zeros_like(Y)
    delta[g[P]] = target - z["x"][P]
    hard[g[P]] = True
    if radius:
        limit = 1.5 * radius
        distance = cKDTree(z["x"][P]).query(Y, distance_upper_bound=limit)[0]
        near = np.flatnonzero(~hard & (distance < limit))
        if len(near):
            t = g[z["t"][z["active"]]]
            local = t[(distance[t] < limit).any(1)]
            L = graph(Y, local) * radius**2
            rhs = -(L @ delta)[near]
            M = eye(len(near), format="csc") + L[near][:, near]
            # Compact support. Leave every remote chart literally unchanged,
            # even when two tightly nested trims lie just below contact.
            fade = np.clip((limit - distance[near]) / radius, 0.0, 1.0)
            delta[near] = splu(M.tocsc()).solve(rhs) * (fade * fade * (3.0 - 2.0 * fade))[:, None]
    X = z["x"] + delta[g]
    X[P] = target
    return X, joined


def tessellate(z, b, pins, cuts, X):
    order = []
    faces = []
    uv = []
    spans = {}
    targets = []
    surface = z.get("sourceSurface")
    added = []
    for (a, v), path in sorted(cuts.items()):
        s = len(X) + len(uv)
        t = knots(b["x"][path])[1:-1, None]
        uv.extend((1.0 - t) * z["uv"][a] + t * z["uv"][v])
        if surface is not None:
            added.extend((1.0 - t) * surface[a] + t * surface[v])
        targets.extend(path[1:-1])
        segments = [a, *range(s, s + len(t)), v]
        spans[a, v] = segments
        spans[v, a] = segments[::-1]
    # Hidden variants sharing a native edge get the same subdivisions.
    # Other triangles retain their vertex and material addresses.
    active = np.array(list(pins), int)
    corner = np.isin(z["t"], active)
    changed = np.flatnonzero(corner.sum(1) > 1)
    untouched = np.flatnonzero(corner.sum(1) <= 1)
    for i in changed:
        pending = [tuple(z["t"][i])]
        while pending:
            f = pending.pop()
            for j in range(3):
                u, v, w = f[j], f[(j + 1) % 3], f[(j + 2) % 3]
                route = spans.get((u, v))
                if route is None:
                    continue
                pending.extend((a, c, w) for a, c in zip(route, route[1:]))
                break
            else:
                faces.append(f)
                order.append(i)
    ids = np.arange(len(X), len(X) + len(uv))
    seam = np.r_[active, ids].astype(int)
    af = np.array([*pins.values(), *targets], int)
    W = np.vstack([z["w"], np.zeros((len(uv), z["w"].shape[1]), z["w"].dtype)])
    W[seam] = 0
    columns = [list(z["names"]).index(k) for k in b["names"]]
    W[np.ix_(seam, columns)] = pack(b["w"][af])
    dest = np.concatenate([untouched, np.asarray(order, int)])
    out = dict(
        z,
        t=np.vstack([z["t"][untouched], np.asarray(faces, int).reshape(-1, 3)]),
        x=np.vstack([X, b["x"][np.array(targets, int)]]),
        w=W,
        uv=np.vstack([z["uv"], np.asarray(uv).reshape(-1, z["uv"].shape[1])]),
        slotVertex=seam,
        slotAF=af,
        **{k: z[k][dest] for k in ("typ", "source", "active")},
    )
    start = len(z["sample"])
    if added:
        out["sourceSurface"] = np.vstack([surface, np.asarray(added)])
    out.update(
        slotPins=np.arange(start, start + len(seam)),
        sample=np.vstack([z["sample"], np.repeat(seam[:, None], 3, axis=1)]),
        sw=np.vstack([z["sw"], np.tile([1.0, 0.0, 0.0], (len(seam), 1))]),
    )
    return out


def apply(z, r, b, slot, radius=16.0):
    pins, cuts, paths = instructions(z, r, b, slot)
    report = dict(arcs=len(paths), unresolved=sum(k[-1] != "ok" for k in paths), pins=len(pins))
    if not pins:
        return z, report
    X, shared = compensate(z, pins, b, radius)
    g = tessellate(z, b, pins, cuts, X)
    report.update(
        vertices=len(g["slotVertex"]),
        shared=shared,
        added=len(g["x"]) - len(z["x"]),
        displacement=float(np.linalg.norm(X - z["x"], axis=1).max()),
    )
    return g, report
