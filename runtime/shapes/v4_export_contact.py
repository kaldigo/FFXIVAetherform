"""Bounded final cloth clearance against the skin that the writer will emit."""
import numpy as np
from scipy.spatial import cKDTree

from mesh_crossings import crossing_pairs, self_crossings
from v4_quality import segments, sight
from v4_ring_contact import strict_crossing


def _pairs(c, s):
    i, k = crossing_pairs(c, s).T
    ok = strict_crossing(c[i], s[k])
    return i[ok], k[ok]


def _unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.e-12)


def _normal(g):
    return _unit(np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0]))


def _visible(cloth, skin, selected):
    i, k = _pairs(cloth[selected], skin)
    i = selected[i]
    lines, length = segments(cloth[i], skin[k])
    use = np.flatnonzero(length >= .45)
    if not len(use):
        return i[use], k[use], 0.
    # Same level and inclined rays as the exterior audit, with a little
    # margin for float conversion in the writer.
    geometry = np.vstack([cloth, skin])
    alpha = np.array([.15, .5, .85])[None, :, None]
    keep = []
    for start in range(0, len(use), 300):
        ids = use[start:start+300]
        probes = lines[ids, :1] + (lines[ids, 1:] - lines[ids, :1]) * alpha
        seen = sight(geometry, probes.reshape(-1, 3)).reshape(-1, 3)
        keep.append(ids[(seen >= 0).any(1)])
    ids = np.concatenate(keep)
    return i[ids], k[ids], float(length[ids].sum())


def _separation(a, b):
    # A transverse closure needs to move past the cut edge. For a parallel
    # panel use the outward skin normal, even on double-sided fabric.
    n, m = _normal(a), _normal(b)
    cap = abs((n*m).sum(1)) < .55
    preferred = np.where(cap[:, None], n, m)
    edges = np.cross((np.roll(a, -1, axis=1)-a)[:, :, None],
                     (np.roll(b, -1, axis=1)-b)[:, None])
    edge = _unit(edges).reshape(len(a), 9, 3)
    axes = np.concatenate([preferred[:, None], edge, -edge], axis=1)
    score = (axes @ b.transpose(0, 2, 1)).max(2) - (axes @ a.transpose(0, 2, 1)).min(2)
    score[(axes * preferred[:, None]).sum(2) < .85] = np.inf
    choice = score.argmin(1)
    row = np.arange(len(a))
    return axes[row, choice], np.clip(score[row, choice] + .10, 0., 1.3), cap


def _field(tree, x, triangles, axis, strength, cap, broad):
    radius = 20. if broad else 4.
    delta, peak = np.zeros_like(x), np.zeros(len(x))
    for start in range(0, len(triangles), 256):
        points = x[triangles[start:start+256].ravel()]
        links = tree.sparse_distance_matrix(cKDTree(points), radius, output_type='coo_matrix')
        r, c = links.row, start + links.col // 3
        falloff = (1.-links.data/radius)**2
        if broad:
            # Keep close overlapping layers together in the contact core.
            falloff = np.where(cap[c], falloff, np.minimum(1., (radius-links.data)/8.))
        w = strength[c] * falloff
        np.add.at(delta, r, axis[c] * w[:, None]**3)
        np.maximum.at(peak, r, w)
    return _unit(delta) * peak[:, None]


def _opposite_surface(body):
    x = np.array([v['position'] for v in body['vertices']])*1000
    lookup = {v['vertex']: i for i, v in enumerate(body['vertices'])}
    return x[np.array([lookup[j] for j in body['indices']]).reshape(-1, 3)]


def _waist_edges(native):
    from waist_interface import boundary, weld

    def edges(body):
        x = np.array([v['position'] for v in body['vertices']])*1000
        lookup = {v['vertex']: i for i, v in enumerate(body['vertices'])}
        t = np.array([lookup[j] for j in body['indices']]).reshape(-1, 3)
        return x[boundary(t, weld(x))[0]]

    a, b = edges(native['_top']), edges(native['_dwn'])
    return a[cKDTree(b.mean(1)).query(a.mean(1))[0] < .01]


def _waist_recess(cloth, skin, parent, pins, raw, sk, i, k, native):
    # A transverse closure that ends at the waist can pass the upper
    # skin edge only to emerge through the lower body. Keep its rim just
    # inside the shared perimeter without moving either side of the join.
    cap = abs((_normal(cloth[i])*_normal(skin[k])).sum(1)) < .55
    ids = i[cap]
    if not len(ids) or not native.get('sourceInterfaces'):
        return cloth
    source = raw[parent[ids]]
    shared = cKDTree(raw[sk].reshape(-1, 3)).query(source)[0].min(1) < .01
    ids = ids[shared]
    if not len(ids):
        return cloth
    edges = _waist_edges(native)
    if not len(edges):
        return cloth
    z = edges[:, 0]
    v = edges[:, 1]-z
    radial = (edges.mean(1)-edges.mean((0, 1)))*[1, 0, 1]
    normal = _unit(np.cross(v, [0., 1., 0.]))
    normal *= np.sign((radial*normal).sum(1))[:, None]
    patch = np.flatnonzero(np.isin(parent, parent[ids]))
    result = cloth
    for step in range(2):
        if step:
            i, k, _ = _visible(result, skin, patch)
            ids = i[abs((_normal(result[i])*_normal(skin[k])).sum(1)) < .55]
        if not len(ids):
            break
        x, inv = np.unique(result.reshape(-1, 3).round(5), axis=0, return_inverse=True)
        t = inv.reshape(-1, 3)
        nodes = np.unique(t[ids])
        rel = x[nodes, None]-z
        u = ((rel*v).sum(2)/(v*v).sum(1)).clip(0, 1)
        diff = rel - u[:, :, None]*v
        j = np.linalg.norm(diff, axis=2).argmin(1)
        offset = diff[np.arange(len(nodes)), j]
        depth = np.maximum(0., (normal[j]*offset).sum(1)+.8)
        eligible = (np.linalg.norm(offset, axis=1) < 10.) & (depth > 0.)
        if not eligible.any():
            break
        links = cKDTree(x).sparse_distance_matrix(cKDTree(x[nodes[eligible]]), 24., output_type='coo_matrix')
        r, h = links.row, links.col
        w = depth[eligible][h]*(1.-links.data/24.)
        axis = np.zeros_like(x)
        np.add.at(axis, r, normal[j[eligible][h]]*w[:, None]**3)
        peak = np.zeros(len(x))
        np.maximum.at(peak, r, w)
        peak[t[pins]] = 0.
        result = result - (_unit(axis)*peak[:, None])[t]
    return result


def _shared_field(tree, x, triangles, axis, strength):
    # Translate both sides of a narrow trim together. Use one vector
    # in each contact core and taper it smoothly into nearby fabric.
    pts = x[triangles].mean(1)
    groups = cKDTree(pts).query_ball_tree(cKDTree(pts), 16.)
    result = np.zeros_like(x)
    total = np.zeros(len(x))
    for i, near in enumerate(groups):
        vec = _unit(np.sum(axis[near] * strength[near, None], axis=0))
        width = np.linalg.norm(x[triangles[i]]-pts[i],axis=1).max()
        ids = tree.query_ball_point(pts[i],width+40.)
        d = np.linalg.norm(x[ids]-pts[i],axis=1)
        w = np.clip((width+40.-d)/25.,0.,1.)
        w *= w*(3.-2.*w)
        result[ids] += (strength[near].max()*w)[:,None]*vec
        total[ids] += w
    return result / np.maximum(1.,total[:,None])


def solve(cloth, skin, parent, pins, sk, raw, native=None, slot=None):
    prior = np.zeros(len(raw), bool)
    ci = np.flatnonzero(~sk)
    prior[ci[_pairs(raw[ci], raw[sk])[0]]] = True
    selected = np.flatnonzero(~prior[parent])
    if not len(selected):
        return cloth, dict(before=0, after=0)
    i, k, length = _visible(cloth, skin, selected)
    report = dict(before=len(i), after=len(i))
    if not len(i):
        return cloth, report

    result, detail = _repair(cloth, skin, parent, pins, raw, sk, native, slot,
                             selected, i, k, length, report, False)
    if (detail.get('rejected') == 'cloth contact' and len(i) <= 64
            and slot == '_top' and native is not None):
        # A transverse trim can collide with its own lining when pushed
        # sideways. Retry on the original assembly along the skin normals.
        alt, retry = _repair(cloth, skin, parent, pins, raw, sk, native, slot,
                             selected, i, k, length, report, True)
        if retry['after'] == 0:
            return alt, dict(retry, sharedNormal=True)
    return result, detail


def _repair(cloth, skin, parent, pins, raw, sk, native, slot,
            selected, i, k, length, report, shared):
    recessed = cloth if native is None else _waist_recess(cloth, skin, parent, pins, raw, sk, i, k, native)
    base, inv = np.unique(cloth.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    t = inv.reshape(-1, 3)
    fixed = np.unique(t[pins])
    tree = cKDTree(base)
    x = base.copy()
    # Follow the affected source patches as the intersection migrates
    # between their children. Never chase contacts across the whole model.
    patch = selected[np.isin(parent[selected], parent[i])]
    for step in range(2 if shared else 8):
        axis, strength, cap = _separation(x[t[i]], skin[k])
        if shared:
            x += _shared_field(tree, x, t[i], _normal(skin[k]), strength)
        else:
            x += _field(tree, x, t[i], axis, strength, cap, step > 0 or length > 40.)
        x[fixed] = base[fixed]
        x = base + _unit(x-base) * np.minimum(np.linalg.norm(x-base, axis=1, keepdims=True), 5.)
        local, k = _pairs(x[t[patch]], skin)
        i = patch[local]
        if not len(i):
            break
    moved = recessed + (x-base)[t]
    distance = float(np.linalg.norm(moved-cloth, axis=2).max())
    if distance > (2. if shared else 6.):
        return cloth, dict(report, rejected='displacement')
    active = np.any(moved != cloth, axis=(1, 2))
    def clashes(g):
        pairs = self_crossings(g, t, 1.e-8, moving=active, test=strict_crossing)
        return set(map(tuple, pairs))
    if np.any((_normal(moved[active])*_normal(cloth[active])).sum(1) <= 0):
        return cloth, dict(report, rejected='orientation')
    if clashes(moved) - clashes(cloth):
        return cloth, dict(report, rejected='cloth contact')
    left, _, remaining = _visible(moved, skin, selected)
    if len(left) >= report['before'] or remaining >= length:
        return cloth, dict(report, rejected='no improvement')
    if (shared or recessed is not cloth) and slot in ('_top', '_dwn'):
        other = _opposite_surface(native['_dwn' if slot == '_top' else '_top'])
        changed = np.flatnonzero(active)
        after, _, _ = _visible(moved, other, changed)
        if len(after):
            before, _, _ = _visible(cloth, other, changed)
            if len(after) > len(before) or not np.isin(after, before).all():
                return cloth, dict(report, rejected='opposite side of waist')
    return moved, dict(report, after=len(left), maxMoveMm=distance)


def final_clearance(draws, high, native, slot):
    skin = [d for d in draws if d['skin']]
    fabric = [d for d in draws if not d['skin'] and d['faces']]
    if len(skin) != 1 or not fabric or not skin[0]['faces']:
        return dict(skipped=True)
    part = high['sourceMesh']
    sk = part == skin[0]['mesh']
    parents, corners = [], []
    for draw in fabric:
        start = np.flatnonzero(part == draw['mesh'])[0]
        for face in draw['faces']:
            parents.append(start + face['corners'][0]['nativeFace'])
            corners.extend(face['corners'])
    cloth = np.array([c['positionMm'] for c in corners]).reshape(-1, 3, 3)
    pins = np.array([bool(c.get('waistPin')) for c in corners]).reshape(-1, 3)
    body = np.array([[c['positionMm'] for c in f['corners']] for f in skin[0]['faces']])
    result, report = solve(cloth, body, np.asarray(parents), pins, sk, high['sourcePosition'], native, slot)
    if result is not cloth:
        for idx in np.flatnonzero(np.any(result != cloth, axis=2).ravel()):
            corners[idx]['positionMm'] = result.reshape(-1, 3)[idx].tolist()
    return report
