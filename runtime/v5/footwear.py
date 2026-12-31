"""Pose the AF foot inside a shoe with a verified outer shell.

The stock shoe is a better reference for heel pitch and toe room than the
starter sandals. Use a welded skin + shoe enclosure with a single ankle
opening or a closed boot. Keep the actual AF topology, nails, UVs and weights.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree, ConvexHull, QhullError


# Cross sections perpendicular to the diagonal from the ankle to the toes.
FRAME = np.array([[1., 0., 0.], [0., 1., -1.], [0., 1., 1.]]) / [1., np.sqrt(2.), np.sqrt(2.)]
ANGLES = np.arange(128) * (2.0 * np.pi / 128)
RAYS = np.c_[np.cos(ANGLES), np.sin(ANGLES)]


def length(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / length(x).clip(1.0e-12)[..., None]


def ramp(x):
    a = x.clip(0., 1.)
    return (3. - 2. * a) * a * a


def components(n, edges):
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def connectivity(tri):
    # A native material split can straddle a decimal rounding boundary.
    x, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    pairs = cKDTree(x).query_pairs(0.01, output_type="ndarray")
    if len(pairs):
        labels = components(len(x), pairs)
        _, head, alias = np.unique(labels, return_index=True, return_inverse=True)
        x, ids = x[head], alias.ravel()[ids]
    ids = ids.reshape(-1, 3)
    edges = ids[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    labels = components(len(x), edges)
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return labels[ids[:, 0]], x, labels, edges, count


def shell(tri, skin=None):
    # Nail plates are separate from the main foot. A bow or a separate
    # strap can similarly have more triangles than the shoe it decorates.
    face, x, labels, edges, count = connectivity(tri)
    if skin is None:
        group = np.bincount(face).argmax()
    else:
        shared = np.intersect1d(face[skin], face[~skin])
        if len(shared) != 1:
            return
        group = shared[0]
    live = face == group
    open_edges = edges[(labels[edges[:, 0]] == group) & (count == 1)]
    if not len(open_edges):
        return
    # An attached sole or double-sided decoration can share more than
    # two faces at an internal edge. Only the open rim defines the socket.
    rim, links, degree = np.unique(open_edges, return_inverse=True, return_counts=True)
    if (degree != 2).any():
        return
    links = links.reshape(-1, 2)
    loop = components(len(rim), links)
    if skin is not None and loop.max() != 0:
        return
    # Caps exist only for sampling. Never add them to the exported skin.
    # The AF toe nail holes are capped independently from the ankle.
    centers = np.array([x[rim[loop == j]].mean(0) for j in range(loop.max() + 1)])
    center = centers[loop[links[:, 0]]]
    cap = np.concatenate([x[open_edges], center[:, None]], axis=1)
    ankle = cap[loop[links[:, 0]] == centers[:, 1].argmax(), :2, :]
    return tri[live], live, cap, ankle


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def sections(tri, stations, skin=None):
    projected = tri @ FRAME
    low, high = projected[:, :, 2].min(1), projected[:, :, 2].max(1)
    centers, segments = [], []
    for s in stations:
        idx = np.flatnonzero((low <= s) & (high > s))
        if not len(idx):
            return
        a = projected[idx]
        b = np.roll(a, 1, axis=1)
        select = (a[:, :, 2] > s) != (b[:, :, 2] > s)
        p, q = a[select], b[select]
        frac = ((s - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]
        points = p[:, :2] + frac * (q[:, :2] - p[:, :2])
        lo, hi = points.min(0), points.max(0)
        if np.min(hi - lo) < 1.e-5:
            return
        if skin is None and s > 0:
            # The gaps between toes aren't part of the shoe contour.
            try:
                curve = points[ConvexHull(points).simplices]
            except QhullError:
                return
        else:
            curve = points.reshape(-1, 2, 2)
        segments.append((curve, idx))
        # Use the side walls to keep narrow heel pillars out of the center.
        mid = (lo + hi) * 0.5
        side = np.abs(points[:, 0] - mid[0]) > (hi[0] - lo[0]) * 0.25
        mid[1] = 0.5 * (hi[1] + points[side, 1].min())
        centers.append(mid)
    centers = gaussian_filter1d(centers, 1.2, axis=0, mode="nearest")
    lengths = np.empty((len(centers), len(RAYS)))
    covered = np.zeros_like(lengths)
    for j, (curve, idx) in enumerate(segments):
        edge = curve[:, 1] - curve[:, 0]
        a = curve[:, 0] - centers[j]
        den = cross(RAYS[:, None], edge)
        den[np.abs(den) < 1.e-10] = 1.e-10
        r = cross(a, edge) / den
        u = cross(a, RAYS[:, None]) / den
        r[(u < -1.e-8) | (u > 1. + 1.e-8)] = 0.
        if skin is None:
            distance = r.max(1)
            valid = distance > 0.
        else:
            # Take the first exit from the cavity, not the far side of a heel.
            exits = np.where(r > 0.01, r, np.inf)
            hit = np.argmin(exits, axis=1)
            distance = exits[np.arange(len(r)), hit]
            valid = np.isfinite(distance)
        if not valid.any():
            return
        lengths[j] = np.interp(ANGLES, ANGLES[valid], distance[valid], period=2 * np.pi)
        if skin is not None:
            # A ray can miss the wall near a narrow heel or a sloped cuff.
            # Interpolate the material on the same arc as the radius. Using
            # argmin on a row of infinities would select the first triangle.
            covered[j] = np.interp(ANGLES, ANGLES[valid], ~skin[idx[hit[valid]]], period=2 * np.pi)
    return centers, lengths, covered


def smooth(values, along, around):
    out = gaussian_filter1d(values, along, axis=0, mode="nearest")
    return gaussian_filter1d(out, around, axis=1, mode="wrap")


def field(x, delta):
    # Sample displacement uniformly in space. A dense toe or nail chart
    # must not outweigh a sparse instep. Coincident points move identically.
    _, idx = np.unique((x / 5.).round(), axis=0, return_index=True)
    grid = cKDTree(x[idx])
    kernel = cKDTree(x).sparse_distance_matrix(grid, 30., output_type="coo_matrix")
    kernel.data = np.exp(-0.5 * (kernel.data / 10.) ** 2)
    return (kernel @ delta[idx]) / np.asarray(kernel.sum(axis=1))


def lookup(values, row, angle):
    periodic = np.c_[values[:, -1], values, values[:, 0]]
    return map_coordinates(periodic, [row, angle + 1], order=1, mode="nearest")


def radial(xy, center, row):
    axis = np.arange(len(center))
    origin = np.column_stack([np.interp(row, axis, v) for v in center.T])
    ray = xy - origin
    angle = np.mod(np.arctan2(ray[:, 1], ray[:, 0]) * len(RAYS) / (2. * np.pi), len(RAYS))
    return ray, angle, origin


def heel_reserve(cavity, radius, cover):
    # Reserve room only where the last would expand the heel near exposed
    # skin. A fully enclosed sole needs its full depth to support the arch.
    near_opening = ramp((1. - smooth(cover, 3., 6.)) / 0.1)
    expansion = np.maximum(cavity - radius, 0.)
    margin = np.minimum(2., 0.5 * radius) * ramp(expansion / 2.)
    return near_opening * (expansion + margin)


def enclosed(x, shoe, cuff):
    """Require a closed forefoot and actual evidence that the AF toes protrude."""
    face, points, labels, edges, count = connectivity(shoe)
    group = np.bincount(face).argmax()
    live = face == group
    rim = edges[(labels[edges[:, 0]] == group) & (count == 1)]
    fixed = cuff[:, :, 1].min()
    outer = shoe[live]
    foot = outer[outer[:, :, 1].min(1) < fixed]
    span = np.ptp(x[:, 2])
    if not len(foot) or span < 1. or fixed < 1.:
        return
    # A separate shank can overlap a short boot instead of sharing its
    # ankle loop. Require coverage above the ankle, with all openings high
    # and behind the forefoot. Never infer a closed last from an open toe.
    if points[rim, 1].min(initial=np.inf) <= cuff[:, :, 1].max():
        floor = foot[:, :, 1].min()
        if (shoe[:, :, 1].max() <= cuff[:, :, 1].max()
                or points[rim, 1].min() < floor + 0.75 * (fixed - floor)
                or points[rim, 2].max() > x[:, 2].max() - span / 3.):
            return
    elif outer[:, :, 1].max() < fixed:
        return
    if np.ptp(foot[:, :, 2]) < 0.58 * span:
        return
    # Empty armour and a high heel are both closed. Only pose a foot
    # with sustained pressure over the front or rear third. A high heel
    # can miss the heel cup even when the toe box is wide enough.
    from v4_deformation import normals, surface

    toe = x[:, 2] > x[:, 2].max() - span / 3.
    heel = x[:, 2] < x[:, 2].min() + span / 3.
    pressure = surface(x, outer, normals(outer))[-1] > 4.
    if not any(np.count_nonzero(pressure & zone) > np.count_nonzero(zone) / 4 for zone in (toe, heel)):
        return
    return outer, live, np.empty((0, 3, 3)), cuff


def follow_pitch(x, stations, target, center, axis, fixed):
    """Move the whole section together when the natural toe points past a steep sole."""
    local = x @ FRAME
    u = local[:, 2]
    # Fit the centreline, rather than pulling individual nail and toe
    # vertices towards opposing walls at the sharp turn of the instep.
    def spine(points):
        smoothed = gaussian_filter1d(points, 3., axis=0, mode="nearest")
        return np.column_stack([np.interp(u, stations, column) for column in smoothed.T])

    span = np.ptp(stations)
    phase = (u - stations[0]) / span
    z = u + np.interp(u, stations, target - stations)
    z -= 0.055 * span * ramp((phase - 0.40) / 0.55)
    lateral = spine(axis) + 0.65 * (local[:, :2] - spine(center))
    posed = np.c_[lateral, z] @ FRAME.T
    blend = ramp((0.98 * fixed - x[:, 1]) / (0.53 * fixed))
    return x + (posed - x) * blend[:, None]


def pose(x, t, shoe, skin, *, pitch=None):
    foot = shell(x[t])
    if foot is None:
        return
    body, _, holes, cuff = foot
    last = shell(shoe, skin) if skin.any() else enclosed(x, shoe, cuff)
    if last is None:
        return
    outer, live, cap, rim = last
    skin = skin[live]
    extent = np.ptp(outer[:, :, 2]) if skin.any() else np.ptp(x[:, 2])
    # Require an ankle opening and a covered toe. A sandal bottom or
    # an independent cuff doesn't establish a closed front.
    if extent < 1. or length(cuff.mean((0, 1)) - rim.mean((0, 1))) > 0.12 * extent:
        return
    if skin.any() and outer[skin, :, 2].max() > outer[:, :, 2].max() - 0.11 * extent:
        return
    body = np.vstack([body, holes])
    outer = np.vstack([outer, cap])
    skin = np.r_[skin, np.ones(len(cap), bool)]
    a, b = (body @ FRAME)[:, :, 2], (outer @ FRAME)[:, :, 2]
    start, end = max(a.min(), b.min()) + 1.2, a.max()
    if min(end, b.max()) - start < 0.6 * extent:
        return
    stations = np.linspace(start, end - 2., 108)
    # Keep the ankle and rear arch in place. Redistribute length toward
    # the toe, reserving tip space for the nail plates and foot rotation.
    span = end - start
    bend = start + 0.38 * span
    # Pitch changes the projected length. Allow that motion without
    # stretching the toes to the end of a long decorative shoe.
    tip = min(b.max() - 6., end + 0.10 * span)
    if bend >= tip:
        return
    mapped = PchipInterpolator([start, bend, end], [start, bend, tip])
    target = mapped(stations)
    src = sections(body, stations)
    dst = sections(outer, target, skin)
    if src is None or dst is None:
        return
    center, radius, _ = src
    axis, wall, cover = dst
    if not skin.any() and np.ptp(outer[:, :, 2]) < 0.85 * extent:
        fixed = cuff[:, :, 1].min()
        if pitch is not None:
            pitch.append(True)
        return follow_pitch(x, stations, target, center, axis, fixed), fixed
    covered = smooth(cover, 1.8, 3.5)
    forefoot = ramp((stations[:, None] - 16.) / 36.)
    # The exposed instep has no offset. Leave extra room inside closed
    # material for the toes to flex without changing the sole shape.
    cavity = np.maximum(wall - covered * 4. * (1. + 0.6 * forefoot), wall * 0.48)
    cavity *= 1. - 0.18 * forefoot * covered
    # Filling the heel counter can pull skin through its rim when the
    # ankle bends. Taper the reserve out by midfoot.
    rear = ramp((0.5 - (stations[:, None] - start) / span) / 0.2)
    cavity -= covered * rear * heel_reserve(cavity, radius, cover)
    local = x @ FRAME
    row = (local[:, 2] - start) / (stations[1] - stations[0])
    ray, angle, _ = radial(local[:, :2], center, row)
    size = lookup(smooth(radius, 2.5, 3.5), row, angle)
    change = lookup(smooth(cavity - radius, 2.5, 3.5), row, angle)
    _, _, offset = radial(local[:, :2], axis, row)
    xy = offset + ray * (1. + change / size.clip(1.))[:, None]
    fit = np.c_[xy, mapped(local[:, 2])] @ FRAME.T
    fit = x + field(x, fit - x)

    # Check the smoothed positions against the unsmoothed front walls.
    # Spread the residual through the same field, including separate nails.
    local = fit @ FRAME
    row = np.interp(local[:, 2], target, np.arange(len(target)))
    ray, angle, _ = radial(local[:, :2], axis, row)
    deficit = np.clip(length(ray) - lookup(wall, row, angle) + 5., 0., 9.)
    front = lookup(covered, row, angle) * ramp(row / len(target) * 5. - 2.)
    correction = (deficit * front)[:, None] * unit(ray)
    fit -= 2. * field(fit, np.c_[correction, np.zeros(len(x))] @ FRAME.T)
    fixed = cuff[:, :, 1].min()
    # Keep the upper shank at its original radius too. A fixed-length fade
    # at the socket can pull the ankle into a band sewn below that loop.
    # The arch and toe receive the full correction below half the height.
    height = max(20., fixed - shoe[:, :, 1].min())
    cut = fixed - 0.24 * height
    y = x + (fit - x) * ramp((cut - x[:, 1]) / (0.26 * height))[:, None]
    return y, fixed


def cross_normal(x, t):
    a, b, c = x[t].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def transport_normals(x, y, t, n, locked):
    """Rotate the authored AF normals with the foot, keeping the socket exact."""
    before, after = cross_normal(x, t), cross_normal(y, t)
    good = length(before) > 1.e-8
    if ((np.sum(before * after, axis=1) <= 0) & good).any():
        return
    if (length(after) < 0.1 * length(before)).any():
        return
    # Share the local rotation across UV duplicates without erasing the
    # original shading split. Do not generate replacement skin normals.
    _, alias = np.unique(x.round(6), axis=0, return_inverse=True)
    alias = alias.ravel()

    def support(faces):
        totals = np.zeros_like(x)
        for col in t.T:
            np.add.at(totals, alias[col], faces)
        return unit(totals[alias])

    a, b = support(before), support(after)
    v = np.cross(a, b)
    cross_n = np.cross(v, n)
    out = n + cross_n + np.cross(v, cross_n) / (1. + np.sum(a * b, axis=1, keepdims=True)).clip(1.e-8)
    out[locked] = n[locked]
    return out


def active_triangles(item, meshes):
    """A hidden variant cannot close a toe or open a second socket."""
    import json
    from pathlib import Path
    from native_visibility import variant_visible

    evidence = item["nativeEvidence"]
    if not evidence["verified"] or item["mask"] == 1023:
        return
    meta = json.loads(Path(item["path"]).read_bytes())
    if meta["sha256"] != evidence["sourceHash"]:
        return
    tables = meta["tables"]
    use = variant_visible(tables["Attributes"], evidence["submeshMasks"], item["mask"])
    for mesh in meshes:
        desc = meta["levels"][0]["meshes"][mesh["mesh"]]
        first = desc["subMeshStart"]
        show = np.ones(len(mesh["triangles"]), bool)
        for j in range(first, first + desc["subMeshCount"]):
            if not use[j]:
                sub = tables["SubMeshes"][j]
                start = (sub["IndexOffset"] - desc["startIndex"]) // 3
                show[start : start + sub["IndexCount"] // 3] = False
        mesh["triangles"] = mesh["triangles"][show]


def heel_share(gain):
    # Recover at most half the lost rise. The reserve must also taper to
    # zero as the acceptable adjustment approaches half the full step.
    return min(.5 * (1. - gain), max(0., gain - .5))


def adapt(part, source, item=None):
    """Bind only when both complete feet have an unambiguous enclosing shell."""
    from body_inputs import decode

    items = list(decode(source))
    if item is not None:
        active_triangles(item, items)
        items = [m for m in items if len(m["triangles"])]
    if not any(not i["skin"] for i in items):
        return part, None
    tri = np.vstack([i["positions"][i["triangles"]] for i in items])
    skin = np.repeat([i["skin"] for i in items], [len(i["triangles"]) for i in items])
    x, t = part["positions"], part["triangles"]
    # A boot can be sewn into a full costume. Exclude the upper dress,
    # keeping a collar above the ankle to test the shell for openings.
    low = tri[:, :, 1].min(1) < 1.6 * x[:, 1].max()
    if not low.any():
        return part, None
    if not skin[low].any():
        tri, skin = tri[low], skin[low]
    elif item is not None and item["slot"] != "_sho":
        return part, None
    y = x.copy()
    locked = np.ones(len(x), bool)
    pitch = []
    for side in (-1, 1):
        ids = np.flatnonzero(x[:, 0] * side > 0)
        faces = t[(x[t, 0] * side > 0).all(1)]
        mask = (tri[:, :, 0] * side > 0).all(1)
        if not len(faces) or not mask.any():
            return part, None
        result = pose(x[ids], np.searchsorted(ids, faces), tri[mask], skin[mask], pitch=pitch)
        if result is None:
            return part, None
        y[ids], cuff = result
        locked[ids] = x[ids, 1] >= cuff
    if not np.isfinite(y).all() or len(pitch) == 1:
        return part, None
    # A solid boot can have a narrow tip or a heel pillar. Use one gain
    # on both feet and back off if any skin or nail triangle would fold.
    if not skin.any():
        # When limiting a large pitch change, keep part of the vertical
        # heel lift. Dropping that motion uniformly pushes the back of the
        # foot through the heel cup. The toe and socket stay independent.
        length_z = np.ptp(x[:, 2])
        heel = ramp((x[:, 2].min() + .75 * length_z - x[:, 2]) / (.38 * length_z))
        blend = ramp((x[locked, 1].min() - x[:, 1]) / (.40 * length_z))
        reserve = np.max(y[:, 1] - x[:, 1]) * heel * blend
        reserve[locked] = 0.
    for gain in (1.,) if skin.any() or pitch else (.8, .7, .6, .5, .4):
        posed = y if gain == 1. else x + gain * (y - x)
        if gain < 1.:
            # A foot that needed substantial backoff cannot safely use
            # more independent lift as the main adjustment gets smaller.
            posed[:, 1] += heel_share(gain) * reserve
        normals = transport_normals(x, posed, t, part["normals"], locked)
        if normals is not None:
            return dict(part, positions=posed, normals=normals), dict(maxDisplacementMm=float(length(posed - x).max()))
    return part, None
