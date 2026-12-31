import numpy as np
from shell_fit import vd
from shell_fit import unique
from shell_fit import available_edges
from unbend import length
from folded_edge import partners


def select(z, pin, body, band, level=1.0, minimum=21.0, free=False):
    # Select de-duplicated edges, not triangles. All incident UV charts on
    # both sides of a return must use the same geometric split.
    t = z["t"]
    raw = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, weld = unique(z["x"].round(6))
    first, index = unique(np.sort(weld[raw], 1))
    edge = raw[first]
    active = np.zeros(len(edge), bool)
    active[index[z["active"].repeat(3)]] = True
    active = available_edges(z, weld, *edge.T, active)
    material = z["parent"][z["source"]]
    secure = z["active"] & (band[material] > 0)
    eligible = np.zeros(len(edge), bool)
    eligible[index[secure.repeat(3)]] = True
    x = z["x"]
    span = length(x[edge[:, 0]] - x[edge[:, 1]])
    sel = np.flatnonzero(eligible & active & (span > minimum))
    if not len(sel):
        return
    a, c = edge[sel].T
    points, idx = np.unique(edge[sel], return_inverse=True)
    idx = idx.reshape(-1, 2)
    mid = 0.5 * (x[a] + x[c])
    tris = body["x"][body["t"]]
    probe = np.vstack((mid, x[points]))
    dist, f, bc, p, _, gap = vd.surface(probe, tris, vd.normals(tris))
    target = np.einsum("ij,ijk->ik", bc, body["w"][body["t"][f]])
    n = len(mid)
    left, right = target[n:][idx].transpose(1, 0, 2)
    # For linear skinning, midpoint error includes a cross term between
    # the edge vector and the change in support across the edge. The
    # second term detects a short flexion band between similar corners.
    slope = 0.25 * length(left - right)
    curve = length(target[:n] - 0.5 * (left + right))
    drift = span[sel] * (slope + 0.5 * curve)
    room = np.maximum(0.0, gap[:n])
    close = (dist[:n] < 22.0) & (dist[n:][idx].max(1) < 36.0)
    if free:
        close |= (dist[:n] < 46.0) & (dist[n:][idx].min(1) < 12.0)
    risk = close & (drift > level * (2.0 + room * 0.5))
    if not risk.any():
        return
    seed = np.zeros(len(edge), bool)
    seed[sel[risk]] = True
    companions = partners(z, edge, seed, active, pin, 10.0)
    choice = seed | (companions >= 0)
    return edge, choice


def refine(z, pin, body, band, split, *, level=1.0, rounds=2, minimum=21.0, free=False, stats=None):
    if not np.any(band):
        return z
    for _ in range(rounds):
        result = select(z, pin, body, band, level, minimum, free)
        if result is None:
            break
        edge, choice = result
        trial = split(z, body, edge, choice)
        if trial is z:
            raise ValueError("Lost a selected material segment")
        # Midpoints remain on the original triangles. They are material
        # samples, not skin anchors. The existing free support solve uses
        # their individual positions and the same fitting mesh.
        added = np.arange(len(z["x"]), len(trial["x"]))
        if stats is not None:
            stats.append(len(added))
        trial["sample"] = np.vstack([z["sample"], np.repeat(added[:, None], 3, axis=1)])
        trial["sw"] = np.vstack([z["sw"], np.tile([1.0, 0.0, 0.0], (len(added), 1))])
        z = trial
    return z
