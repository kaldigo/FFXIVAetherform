import numpy as np
from scipy.spatial import cKDTree
from shell_fit import unique
from shell_fit import vd
from unbend import unit
from unbend import normal
from unbend import dot
from unbend import length
from fit import pack


def partners(q, edge, seed, active, pin, radius=7.0):
    """Driver edge for each distinct edge, or -1 for an independent edge."""
    x = q["x"]
    auth = q["sourceSurface"]
    driver = np.full(len(edge), -1, int)
    if not seed.any():
        return driver
    _, rev = unique(x.round(6))
    fixed = np.zeros(rev.max() + 1, bool)
    fixed[rev[pin]] = True
    free = active & ~seed & ~fixed[rev[edge]].all(1)
    if not free.any():
        return driver
    a = auth[edge]
    b = x[edge]
    centre = a.mean(1)
    f = np.flatnonzero(seed)
    s = np.flatnonzero(free)
    relation = cKDTree(centre[f]).sparse_distance_matrix(cKDTree(centre[s]), radius, output_type="coo_matrix")
    i = f[relation.row]
    j = s[relation.col]
    if not len(i):
        return driver

    def distance(A):
        same = length(A[i] - A[j]).max(1)
        alternate = length(A[i] - A[j, ::-1]).max(1)
        return np.minimum(same, alternate)

    D = distance(a)
    F = distance(b)
    span = length(a[:, 1] - a[:, 0])
    long = np.minimum(span[i], span[j])
    aligned = np.abs(dot(unit(a[i, 1] - a[i, 0]), unit(a[j, 1] - a[j, 0]))) > 0.85
    accept = aligned & (D < np.minimum(radius, 0.30 * long + 0.5)) & (F < 2.0 * radius)
    i, j, D, F = [v[accept] for v in (i, j, D, F)]
    if not len(i):
        return driver
    # Opposite sides of a return have opposite oriented normals.
    # Use every incident face, including duplicates across UV boundaries.
    t = q["t"]
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, index = unique(np.sort(rev[edges], axis=1))
    n = unit(normal(auth[t]))
    selected = np.union1d(i, j)
    use = np.flatnonzero(np.isin(index, selected) & q["active"].repeat(3))
    adjacent = {int(v): [] for v in selected}
    for k in use:
        adjacent[index[k]].append(k // 3)
    oppose = np.array([(n[adjacent[u]] @ n[adjacent[v]].T).min(initial=1.0) < -0.8 for u, v in zip(i, j)])
    i, j, D, F = [v[oppose] for v in (i, j, D, F)]
    order = np.lexsort((i, D + 0.1 * F, j))
    pick = order[np.unique(j[order], return_index=True)[1]]
    driver[j[pick]] = i[pick]
    return driver


def identify(q, edges, seed, driver):
    # split() groups *raw* edge IDs by UV chart. Its geometric decisions
    # are indexed by welded positions. Convert between these two orders.
    t = q["t"]
    raw = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, rev = unique(q["x"].round(6))
    first, index = unique(np.sort(rev[raw], axis=1))
    if not np.array_equal(raw[first], edges):
        raise ValueError("Wrong split addresses")
    cut = seed | (driver >= 0)
    idx = index[cut[index]]
    chosen, _ = unique(np.sort(raw[cut[index]], axis=1))
    own = idx[chosen]
    target = driver[own]
    map_to = np.full(len(edges), -1, int)
    map_to[own] = np.arange(len(own))
    backed = target >= 0
    mate = map_to[target[backed]]
    if (mate < 0).any() or backed[mate].any():
        raise ValueError("Orphaned split")
    return backed, mate, edges[own]


def insert(q, pin, b, reference, patch, split, *, rounds=2, radius=7.0, follow_motion=False, info=None):
    from race import pbd
    from scoring import racepos
    from skin_address import on_patch

    body = b["x"][b["t"]]
    bn = vd.normals(body)
    pos = reference["x"]
    if all(k in pbd for k in reference["names"]):
        pos = racepos(pos, reference["w"], reference["names"])
    source = unit(normal(pos[reference["t"]]))
    blocked = None
    for iteration in range(rounds):
        for attempt in range(4):
            trial, backing = split(q, pin, body, bn, radius, blocked)
            if trial is q:
                return q, pin
            added = np.arange(len(q["x"]), len(trial["x"]))
            backed, mate, _ = backing
            if len(backed) != len(added):
                raise ValueError("Split width mismatch")
            fixed = added[~backed]
            other = added[backed]
            guide = added[mate]
            mid = trial["x"][added].copy()
            _, face, bc, p, _, _ = vd.surface(trial["x"][fixed], body, bn)
            if patch is not None:
                match = on_patch(patch, p, 0.1)
                if match is not None:
                    ids, fi, uv, points, dist = match
                    face = face.copy()
                    bc = bc.copy()
                    p = p.copy()
                    face[ids] = fi
                    bc[ids] = uv
                    p[ids] = points
            trial["x"][fixed] = p
            trial["x"][other] += trial["x"][guide] - mid[mate]
            changed = (trial["t"] >= len(q["x"])).any(1) & trial["active"]
            cells = trial["t"][changed]
            axes = source[trial["parent"][trial["source"][changed]]]
            bad = dot(unit(normal(trial["x"][cells])), axes) < 0.12
            if not bad.any():
                break
            affected = np.unique(cells[bad])
            rows = affected[affected >= len(q["x"])] - len(q["x"])
            origin = np.arange(len(added))
            origin[backed] = mate
            skip = mid[origin[rows]]
            blocked = skip if blocked is None else np.vstack([blocked, skip])
        else:
            return q, pin
        if info is not None:
            info["followers"] = info.get("followers", 0) + int(len(other))
        trial["w"][fixed] = 0
        cols = [list(trial["names"]).index(n) for n in b["names"]]
        trial["w"][np.ix_(fixed, cols)] = pack(np.einsum("ij,ijk->ik", bc, b["w"][b["t"][face]]))
        if follow_motion:
            trial["w"][other] = trial["w"][guide]
        trial["sample"] = np.vstack((q["sample"], np.repeat(added[:, None], 3, axis=1)))
        trial["sw"] = np.vstack((q["sw"], np.tile([1.0, 0.0, 0.0], (len(added), 1))))
        q = trial
        pin = np.r_[pin, fixed]
    return q, pin
