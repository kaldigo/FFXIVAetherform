"""Construct the common AF waist, wrist and ankle interfaces in neutral space.

UV copies are welded for discovery only. Incompatible hand/foot sockets are
trimmed inside the overlap and reconnected to every body edge before a pose,
race transform or garment analysis is applied.
"""

import numpy as np
from scipy.spatial import cKDTree
from slot_curve import common, welded

PARENT = {"_glv": "_top", "_sho": "_dwn"}
REGION = {"_top": "top", "_dwn": "legs"}


def cycles(tri, group):
    raw = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    e = group[raw]
    _, first, n = np.unique(np.sort(e, axis=1), axis=0, return_counts=True, return_index=True)
    boundary = e[first[n == 1]]
    links = {}
    for a, b in boundary:
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    seen = set()
    for a, b in boundary:
        if a in seen:
            continue
        chain = [a]
        while b != a and b not in seen and len(links[b]) == 2:
            seen.add(b)
            c, d = links[b]
            b, c = (c, b) if c != chain[-1] else (d, b)
            chain.append(c)
        seen.add(a)
        if b == a and len(chain) >= 5:
            yield np.array(chain, int)


def limb_loops(x, t, stock):
    candidates = list(cycles(t, welded(x)))
    if not candidates:
        raise ValueError("Missing AF body boundary")
    result = []
    for side in (-1, 1):
        sample = stock[stock[:, 0] * side > 0]
        if not len(sample):
            raise ValueError("Missing corresponding native socket")
        center = sample.mean(0)
        q = min(candidates, key=lambda ids: np.linalg.norm(x[ids].mean(0) - center))
        if np.linalg.norm(x[q].mean(0) - center) > np.linalg.norm(np.ptp(sample, axis=0)):
            raise ValueError("No nearby AF interface for a native socket")
        result.append(q)
    if np.intersect1d(*result).size:
        raise ValueError("Aliased left and right limbs")
    return result


def bank(weights, old, new):
    w = np.zeros((len(weights), len(new)))
    w[:, [list(new).index(k) for k in old]] = weights
    return w


def outline(a, b):
    x, t = a["positions"], a["triangles"]
    e = common(x, t, b["positions"], b["triangles"])
    return x[np.unique(e)]


def canonical_waist(body, fit, atlas):
    """Use one station for each native UV copy at the waist.

    Treat the upper bare AF route as the address. Do this once in neutral
    space, before shape baking or packing, for both the visible and fitting
    surfaces. Do not weld UVs or choose stations by a world height.
    """
    region = atlas["bodyRegion"] == "top"
    t = body["triangles"]
    if len(t) != len(region) or not np.array_equal(t, fit["triangles"]):
        raise ValueError("Expected a common fitting and render chart")
    upper = t[region]
    lower = t[~region]
    x = body["positions"]
    edges = common(x, upper, x, lower)
    stations = np.unique(edges)
    if not np.all(np.bincount(edges.ravel())[stations] == 2):
        raise ValueError("Open waist loop")
    ids = np.unique(upper)
    _, near = cKDTree(x[ids]).query(x[stations])
    masters = ids[near]
    if len(np.unique(masters)) != len(stations):
        raise ValueError("Ambiguous waist")
    tree = cKDTree(x[masters])
    largest = 0.0
    for surface in (body, fit):
        d, k = tree.query(surface["positions"])
        selected = np.flatnonzero(d < 0.01)
        matched = masters[k[selected]]
        if not set(masters).issubset(selected):
            raise ValueError("Fitting surface has a displaced waist")
        largest = max(largest, float(d[selected].max()))
        for name in ("positions", "normals", "weights"):
            surface[name] = surface[name].copy()
            surface[name][selected] = body[name][matched]
    return dict(stations=len(stations), adjustmentMm=largest)


def strip(outer, inner):
    """Triangulate two closed contours in order, without collapsing either."""
    a, b = len(outer), len(inner)
    x, y = np.vstack([outer, outer[0]]), np.vstack([inner, inner[0]])
    score = np.full((a + 1, b + 1), np.inf)
    prev = np.zeros_like(score, dtype=bool)
    score[0, 0] = 0.0

    def energy(p, q, r):
        u, v = q - p, r - p
        m = np.linalg.norm(np.cross(u, v), axis=-1)
        length = (np.square(u) + np.square(v) + np.square(u - v)).sum(-1)
        return length / np.maximum(m, 1.0e-10) + length * 0.001

    left = energy(x[:-1, None], x[1:, None], y[None])
    down = energy(y[None, :-1], y[None, 1:], x[:, None])
    for i in range(a + 1):
        for j in range(b + 1):
            if i and score[i - 1, j] + left[i - 1, j] < score[i, j]:
                score[i, j] = score[i - 1, j] + left[i - 1, j]
                prev[i, j] = True
            if j and score[i, j - 1] + down[i, j - 1] < score[i, j]:
                score[i, j] = score[i, j - 1] + down[i, j - 1]
                prev[i, j] = False
    faces = []
    i, j = a, b
    while i or j:
        if prev[i, j]:
            faces.append((i % a, (i - 1) % a, a + j % b))
            i -= 1
        else:
            faces.append((i % a, a + (j - 1) % b, a + j % b))
            j -= 1
    return np.array(faces)


def align(outer, inner):
    # Orient the sequences consistently. Anchor to the closest pair.
    def axis(p):
        q = p - p.mean(0)
        return np.cross(q, np.roll(q, -1, axis=0)).sum(0)

    order = np.arange(len(inner))
    if axis(outer) @ axis(inner) < 0:
        order = order[::-1]
    d = np.linalg.norm(outer[:, None] - inner[None, order], axis=-1)
    i, j = np.unravel_index(d.argmin(), d.shape)
    return np.roll(np.arange(len(outer)), -i), np.roll(order, -j)


def connect(part, base, sockets):
    """Use the original matched socket or replace only its overlapping flange."""
    from compare_af_bases import closest_surface, point_triangle

    x = part["positions"].copy()
    t = part["triangles"].copy()
    uv = part["uv"].copy()
    normals = part["normals"].copy()
    names = list(dict.fromkeys(list(part["bones"]) + list(base["bones"])))
    w = bank(part["weights"], part["bones"], names)
    mass = bank(base["weights"], base["bones"], names)
    info = []
    for ids in sockets:
        rim = base["positions"][ids]
        dist, index = cKDTree(rim).query(x)
        matches = dist < 0.01
        active = np.unique(t)
        if len(np.unique(index[active[dist[active] < 0.01]])) == len(rim):
            k = ids[index[matches]]
            x[matches] = base["positions"][k]
            normals[matches] = base["normals"][k]
            w[matches] = mass[k]
            info.append(dict(vertices=len(ids), added=0, trimmed=0))
            continue
        center = rim.mean(0)
        side = x[:, 0] * center[0] > 0
        axis = np.linalg.svd(rim - center, full_matrices=False)[2][-1]
        if axis @ (x[side].mean(0) - center) < 0:
            axis = -axis
        extent = np.linalg.norm(rim - center, axis=1).mean()
        height = (x - center) @ axis
        height[~side] = np.inf
        choices = []
        weld = welded(x)
        # A complete ring of surviving faces is preferable to a point
        # projection which can zipper across a UV split or reverse a face.
        for height0 in np.linspace(0.15, 0.70, 12) * extent:
            use = height[t].min(1) >= height0
            for edge in cycles(t[use], weld):
                if not np.all(side[edge]) or not np.all(height[edge] < height0 + extent):
                    continue
                if np.linalg.norm(x[edge].mean(0) - center) > 1.5 * extent:
                    continue
                if len(edge) < 0.45 * len(ids) or len(edge) > 2.5 * len(ids):
                    continue
                u, v = align(x[edge], rim)
                edge = edge[u]
                patch = strip(x[edge], rim[v])
                points = np.vstack([x[edge], rim[v]])[patch]
                cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                normal = np.vstack([normals[edge], base["normals"][ids[v]]])[patch].mean(1)
                length = np.linalg.norm(cross, axis=1)
                facing = (cross * normal).sum(1) / length.clip(0.00001)
                if facing.min() <= 0:
                    continue
                cost = np.mean(np.sum((points - np.roll(points, 1, axis=1)) ** 2, axis=(1, 2)) / length)
                choices.append((cost, use, edge, v, patch))
        if not choices:
            raise ValueError("No winding-preserving route to the supplied AF socket")
        _, use, edge, v, patch = min(choices, key=lambda a: a[0])
        # Preserve the original chart on both sides of a UV split. A new
        # vertex may need two UV addresses, but has one position and support.
        join = np.r_[edge, np.arange(len(x), len(x) + len(ids))]
        geom = np.vstack([x, rim[v]])
        faces = join[patch]
        probe = geom[faces]
        near = probe + 0.001 * (probe.mean(1, keepdims=True) - probe)
        _, owner, _ = closest_surface(near.reshape(-1, 3), x[t])
        _, bc = point_triangle(probe.reshape(-1, 3), x[t[owner]])
        chart = np.einsum("ij,ijk->ik", bc, uv[t[owner]]).reshape(len(faces), 3, 2)
        # Project corners meeting an island break onto the chart of the
        # triangle interior. Never blend a coordinate across disconnected UVs.
        chart_size = np.ptp(uv[t], axis=1).max(1)
        radius = 2 * np.percentile(chart_size, 99)
        broken = np.flatnonzero(np.ptp(chart, axis=1).max(1) > radius)
        if len(broken):
            _, seeds, _ = closest_surface(probe[broken].mean(1), x[t])
            mid = uv[t].mean(1)
            islands = cKDTree(mid)
            for j, seed in zip(broken, seeds):
                local = t[islands.query_ball_point(mid[seed], radius)]
                dist, bary = point_triangle(probe[j, :, None], x[local][None])
                picked = dist.argmin(1)
                chart[j] = np.einsum("ij,ijk->ik", bary[np.arange(3), picked], uv[local[picked]])
        mapped = geom[faces].reshape(-1, 3)
        # A separate occurrence per corner allows explicit UV seams.
        base_n = np.vstack([normals, base["normals"][ids[v]]])
        base_w = np.vstack([w, mass[ids[v]]])
        idx = np.arange(len(x), len(x) + len(mapped)).reshape(-1, 3)
        positions = np.vstack([x, mapped])
        new_faces = np.vstack([t[use], idx])
        normals = np.vstack([normals, base_n[faces.ravel()]])
        w = np.vstack([w, base_w[faces.ravel()]])
        uv = np.vstack([uv, chart.reshape(-1, 2)])
        x, t = positions, new_faces
        info.append(dict(vertices=len(ids), added=len(patch), trimmed=int((~use).sum())))
    keep, inv = np.unique(t, return_inverse=True)
    out = dict(
        positions=x[keep],
        triangles=inv.reshape(-1, 3),
        normals=normals[keep],
        weights=w[keep],
        bones=np.array(names),
        uv=uv[keep],
        material=part["material"],
    )
    edges = common(base["positions"], base["triangles"], out["positions"], out["triangles"])
    if len(edges) != sum(map(len, sockets)):
        raise ValueError("Unpaired edges after AF socket generation")
    return out, info
