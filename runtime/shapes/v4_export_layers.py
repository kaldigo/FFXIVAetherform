"""Restore source separation at residual exterior contacts in emitted cloth."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from mesh_crossings import self_crossings, crossing_pairs
from v4_quality import segments, sight
from v4_ring_contact import separating_axis, strict_crossing
from v4_export_contact import _normal


def exterior(x, t, skin, native):
    geometry = x[t]
    alias = np.unique(x.round(4), axis=0, return_inverse=True)[1].ravel()
    pairs = self_crossings(geometry, alias[t], 1.e-8, test=strict_crossing)
    pairs = pairs[~strict_crossing(*native[pairs.T])]
    if not len(pairs):
        return pairs
    lines, length = segments(*geometry[pairs.T])
    use = length >= .49
    if not use.any():
        return pairs[:0]
    alpha = np.array([.15, .5, .85])[None, :, None]
    points = lines[use, :1] + alpha * (lines[use, 1:] - lines[use, :1])
    scene = np.vstack([geometry, skin])
    visible = np.concatenate([sight(scene, block.reshape(-1, 3))
                              for block in np.array_split(points, (len(points)+199)//200)])
    return pairs[use][(visible.reshape(-1, 3) >= 0).any(1)]


def _patch(x, t, skin, pairs, locked, source, native, spread):
    # Work in physical vertex groups, never independent UV corners.
    if spread:
        edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        lengths = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
        graph = csr_matrix((lengths, edges.T), shape=(len(x),)*2)
        dist = np.array([dijkstra(graph, directed=False, indices=np.unique(t[p]),
                                 limit=24., min_only=True) for p in pairs.T])
        idx = np.flatnonzero((dist.min(0) < 24.) & ~locked)
    else:
        neighbours = np.isin(t, t[pairs]).any(1)
        idx = np.setdiff1d(t[neighbours], np.flatnonzero(locked))
    if not len(idx) or len(idx) > 2500:
        return
    faces = np.flatnonzero(np.isin(t, idx).any(1))
    y = np.vstack([x, skin.reshape(-1, 3)])
    f = np.vstack([t, np.arange(skin.size//3).reshape(-1, 3) + len(x)])
    a = y[f]
    original = _normal(a[faces])
    lo, hi = a[faces].min((0, 1))-8, a[faces].max((0, 1))+8
    near = np.flatnonzero(((a.min(1) < hi) & (a.max(1) > lo)).all(1))
    alias = np.unique(y.round(4), axis=0, return_inverse=True)[1].ravel()[f]

    def contacts(z):
        g = z[f]
        i, j = crossing_pairs(g[faces], g[near]).T
        i, j = faces[i], near[j]
        use = ~(alias[i, :, None] == alias[j, None, :]).any((1, 2))
        pp = np.unique(np.sort(np.stack([i[use], j[use]], 1), axis=1), axis=0)
        return set(map(tuple, pp[strict_crossing(*g[pp.T])]))

    bad = set(map(tuple, np.sort(pairs, axis=1)))
    old = contacts(y) - bad
    z = y.copy()

    def check(delta):
        if not np.isfinite(delta).all() or np.linalg.norm(delta, axis=1).max() > 3.5:
            return
        z[idx] = ((y[idx]+delta)/1000.).astype(np.float32).astype(float)*1000.
        if ((_normal(z[f[faces]])*original).sum(1) <= 0).any():
            return
        added = contacts(z) - old
        if added:
            pp = np.array(sorted(added))
            cloth = pp[pp[:, 1] < len(t)]
            added -= set(map(tuple, cloth[strict_crossing(*native[cloth.T])]))
        return added

    if spread:
        # On a touching fold no unique source plane may exist. Move both
        # sides equally and taper by distance along their separate sheets.
        axes = [np.linalg.svd(_normal(a[p]), full_matrices=False)[2][0] for p in pairs.T]
        for radius in (12., 24.):
            u = np.clip(1.-dist[:, idx]/radius, 0., 1.)
            w = u*u*(3.-2.*u)
            for distance in (.125, .5, .8, 1.6, 2.2, 3.):
                for axis in axes:
                    for sign in (-1., 1.):
                        delta = (.5*sign*distance*(w[0]-w[1]))[:, None]*axis
                        z[idx] = y[idx]+delta
                        if strict_crossing(*z[f[pairs.T]]).any():
                            continue
                        if check(delta) == set():
                            return idx, z[idx]
        return

    # Solve the nine point-pair inequalities along each source separating
    # axis. Grow the set only when a neighbouring triangle is newly hit.
    inv = np.full(len(y), -1)
    inv[idx] = np.arange(len(idx))
    axes = {}
    for _ in range(8):
        for pair in sorted(bad.difference(axes)):
            ref = source if pair[1] < len(t) else a
            axes[pair] = separating_axis(ref[list(pair)])[1]
        i, j = np.array(list(axes)).T
        left, right = np.broadcast_arrays(f[i, :, None], f[j, None, :])
        left, right = left.ravel(), right.ravel()
        n = np.repeat(np.array(list(axes.values())), 9, 0)
        bound = .015 - ((y[left]-y[right])*n).sum(1)
        ids = inv[np.stack([left, right], 1)]
        val = np.stack([n, -n], 1)
        row, col = np.where(ids >= 0)
        C = coo_matrix((val[row, col].ravel(), (np.repeat(row, 3),
                       (ids[row, col, None]*3+np.arange(3)).ravel())),
                       shape=(len(ids), len(idx)*3)).tocsr()

        def objective(v):
            u = np.minimum(C@v-bound, 0.)
            return .5*(v@v+300*u@u), v+300*(C.T@u)

        result = minimize(objective, (z[idx]-y[idx]).ravel(), jac=True,
                          method='L-BFGS-B', options={'maxiter': 100})
        bad = check(result.x.reshape(-1, 3))
        if bad is None:
            return
        if not bad:
            return idx, z[idx]
        if not bad.difference(axes) or len(axes)+len(bad) > 800:
            return


def restore(x, t, skin, native, source, locked, *, follow=True, radius=20.):
    pairs = exterior(x, t, skin, native)
    if not len(pairs):
        return x, 0, 0
    centers = x[t[pairs]].mean((1, 2))
    tree = cKDTree(centers)
    count, labels = connected_components(tree.sparse_distance_matrix(tree, radius, output_type='coo_matrix'), directed=False)
    trial = x.copy()
    for region in np.argsort(-np.bincount(labels), kind='stable')[:12]:
        patch = pairs[labels == region]
        for spread in (False, True):
            result = _patch(trial, t, skin, patch, locked, source, native, spread)
            if result is not None:
                ids, positions = result
                trial[ids] = positions
                break
    after = exterior(trial, t, skin, native)
    if follow and 0 < len(after) < len(pairs):
        trial, _, _ = restore(trial, t, skin, native, source, locked, follow=False)
        after = exterior(trial, t, skin, native)
    if not set(map(tuple, after)) < set(map(tuple, pairs)):
        return x, len(pairs), len(pairs)
    if np.linalg.norm(trial-x, axis=1).max() > 3.5:
        return x, len(pairs), len(pairs)
    return trial, len(pairs), len(after)


def smooth_patch(x,t,source,locked,pairs,scale):
    owner=np.zeros(len(x),int)
    owner[t.ravel()]=np.arange(t.size)
    rest=source.reshape(-1,3)[owner]
    seeds=np.unique(t[pairs])
    dist=cKDTree(rest[seeds]).query(rest)[0]
    use=np.flatnonzero((dist<scale*4)&~locked)
    tree=cKDTree(rest)
    delta=x-rest
    y=x.copy()
    for start in range(0,len(use),512):
        ids=use[start:start+512]
        links=cKDTree(rest[ids]).sparse_distance_matrix(tree,scale*2.5,output_type='coo_matrix')
        links.data=np.exp(-.5*(links.data/scale)**2)*(1.-(links.data/(scale*2.5))**2)**2
        avg=(links@delta)/np.asarray(links.sum(axis=1))
        f=np.clip((4.-dist[ids]/scale)/3.,0.,1.)
        y[ids]+=(avg-delta[ids])*(f*f*(3.-2.*f))[:,None]
    y[locked] = x[locked]
    return packed(y)


def dense_layers(x, t, skin, native, source, locked, pairs):
    """Recover a common motion field from native addresses, after simplification.

    Only try broad, distributed contact regions. Preserve every anchored group,
    check the rounded mesh and reject new skin intersections or inversions.
    """
    from v4_export_contact import _pairs
    cloth = x[t]
    old = _normal(cloth)
    rest = _normal(source)
    def contacts(g):
        alias = np.unique(g.reshape(-1,3).round(4),axis=0,return_inverse=True)[1]
        return self_crossings(g, alias.reshape(-1,3), 1.e-8, test=strict_crossing)
    def body(g):
        return set(zip(*_pairs(g,skin))) if len(skin) else set()
    baseline = body(cloth)
    prior = contacts(cloth)
    influence = None
    if baseline:
        bound = np.unique(t[[i for i,_ in baseline]])
        distance = cKDTree(x[bound]).query(x)[0]
        f = np.clip(distance/8.,0.,1.)
        influence = (f*f*(3.-2.*f))[:,None]
    for radius in (8.,16.):
        raw = trial = smooth_patch(x,t,source,locked,pairs,radius)
        if influence is not None:
            trial = packed(x+(trial-x)*influence)
            trial[locked] = x[locked]
        step = np.linalg.norm(trial-x,axis=1)
        if not np.isfinite(step).all() or step.max() > 12. or step[locked].any():
            continue
        g = trial[t]
        normal = _normal(g)
        # Taper once around folds introduced at the fixed skin boundary.
        flipped = ((normal*rest).sum(1) <= 0) & ((old*rest).sum(1) > 0)
        if influence is not None and flipped.any():
            bad = np.unique(t[flipped])
            fade = np.minimum(f, cKDTree(x[bad]).query(x)[0]/10.)
            trial = packed(x+(raw-x)*(fade*fade*(3.-2.*fade))[:,None])
            trial[locked] = x[locked]
            g = trial[t]
            normal = _normal(g)
        if np.any(((normal*rest).sum(1) <= 0) & ((old*rest).sum(1) > 0)):
            continue
        if np.any(((normal*old).sum(1) <= 0) & ((normal*rest).sum(1) < (old*rest).sum(1))):
            continue
        if body(g)-baseline or len(contacts(g)) >= len(prior):
            continue
        after = exterior(trial,t,skin,native)
        if len(after) < .5*len(pairs):
            return trial, after
    return x, pairs


def final_layers(draws, high, movement, folder):
    fabric = [d for d in draws if not d['skin'] and d['faces']]
    if not fabric:
        return dict(skipped=True)
    corners, parents, points = [], [], []
    for draw in fabric:
        offset = np.flatnonzero(high['sourceMesh'] == draw['mesh'])[0]
        for face in draw['faces']:
            cs = face['corners']
            parents.append(offset+cs[0]['nativeFace'])
            points.extend(offset+c['nativeFace'] for c in cs)
            corners.extend(cs)
    native = high['sourcePosition'][parents]
    source = np.einsum('ij,ijk->ik', np.array([c['bary'] for c in corners]),
                       high['sourcePosition'][points]).reshape(-1, 3, 3)
    skin = np.asarray([[c['positionMm'] for c in f['corners']]
                      for d in draws if d['skin'] for f in d['faces']]).reshape(-1, 3, 3)
    positions = np.array([c['positionMm'] for c in corners])
    labels, first, inverse = np.unique([c['group'] for c in corners], return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    x = positions[first]
    # The movement pass preserves these exact physical groups. Later
    # contact and edge repairs must obey the same ownership at skin joins.
    anchors = [c['group'] for d in draws if d['skin'] for f in d['faces'] for c in f['corners']]
    shared = np.isin(labels, anchors)
    locked = shared.copy()
    locked[inverse[[bool(c.get('waistPin')) for c in corners]]] = True
    locked[inverse[np.linalg.norm(positions-x[inverse], axis=1) > .0002]] = True
    t = inverse.reshape(-1, 3)
    result, before, after = restore(x, t, skin, native, source, locked)
    result = result.copy()
    # Evaluate duplicate edges after the writer's float32 metre conversion.
    joins = []
    if before or len(exterior(packed(x), t, packed(skin), native)):
        rounded = packed(result)
        surface = packed(skin)
        pairs = exterior(rounded, t, surface, native)
        after = len(pairs)
        before = max(before, after)
        if len(pairs) >= 100:
            trial, remaining = dense_layers(rounded,t,surface,native,source,locked,pairs)
            if len(remaining) < len(pairs):
                result = trial.copy()
                result[locked] = x[locked]
                rounded, pairs, after = trial, remaining, len(remaining)
        proposal, groups = shared_edges(rounded, t, pairs, source, locked)
        if groups:
            trial = packed(proposal)
            remaining = exterior(trial, t, surface, native)
            if (set(map(tuple, remaining)) < set(map(tuple, pairs))
                    and safe_join(rounded, trial, t, surface)
                    and bind(labels, groups, movement, folder)):
                for group in groups:
                    result[group] = trial[group]
                after = len(remaining)
                joins = groups
    # A skin anchor can block a whole panel. Split only that small
    # residual into independent contacts, retaining every welded edge.
    if shared.any() and 0 < after <= 24:
        fixed = locked.copy()
        for group in joins:
            fixed[group] = True
        trial, _, left = restore(packed(result), t, packed(skin), native, source,
                                 fixed, follow=False, radius=2.)
        if left < after and np.linalg.norm(trial-x,axis=1).max() <= 3.5:
            result[~fixed] = trial[~fixed]
            after = left
    dist = np.linalg.norm(result-x, axis=1)
    for i in np.flatnonzero(dist[inverse] > 0.):
        corners[i]['positionMm'] = result[inverse[i]].tolist()
    return dict(before=before, after=after, joined=len(joins), maximumMm=float(dist.max(initial=0.)))


def shared_edges(x, t, pairs, source, locked):
    # A coincident edge with separate render addresses can separate under
    # contact. Never infer a seam from an isolated corner or proximity alone.
    if not len(pairs):
        return x, []
    left, right = pairs.T
    distance = np.linalg.norm(source[left, :, None] - source[right, None], axis=-1)
    close = distance < .001
    unique = close & (close.sum(1)[:, None, :] == 1) & (close.sum(2)[:, :, None] == 1)
    i, j, k = np.where(unique & (unique.sum((1, 2)) >= 2)[:, None, None])
    u, v = t[left[i], j], t[right[i], k]
    ok = (u != v) & (np.linalg.norm(x[u]-x[v], axis=1) < .2)
    if not ok.any():
        return x, []
    ids, inverse = np.unique(np.stack([u[ok], v[ok]]), return_inverse=True)
    g = csr_matrix((np.ones(ok.sum()), tuple(inverse.reshape(2, -1))), shape=(len(ids),)*2)
    count, labels = connected_components(g, directed=False)
    y = x.copy()
    joins = []
    for i in range(count):
        group = ids[labels == i]
        if not locked[group].any():
            y[group] = x[group].mean(0)
            joins.append(group)
    return y, joins


def sync_driver(path, draws):
    """Refresh only the positions of verified bindings after final clearance."""
    if not path.exists():
        return
    with np.load(path) as stored:
        data = dict(stored)
    cloth = [f for d in draws if not d['skin'] for f in d['faces']]
    lookup = {f['id']: f['corners'] for f in cloth}
    groups = data.get('group_ids')
    if groups is None:
        groups = np.unique([c['group'] for f in cloth for c in f['corners']])
    bound = [lookup[face] for face in data['faces']]
    expected = np.array([[c['group'] for c in row] for row in bound])
    if not np.array_equal(groups[data['tri']], expected):
        raise ValueError('Final contact changed skirt group addresses')
    values = np.array([[c['positionMm'] for c in row] for row in bound])
    data['positions'][data['tri']] = values
    if not np.allclose(data['positions'][data['tri']], values, atol=.0002, rtol=0):
        raise ValueError('Final contact split a shared skirt position')
    np.savez(path, **data)



def packed(x):
    return (x.astype(np.float32)/np.float32(1000.)).astype(float)*1000.


def safe_join(x, y, t, skin):
    active = np.any(x[t] != y[t], axis=(1, 2))
    if ((_normal(x[t[active]])*_normal(y[t[active]])).sum(1) <= 0).any():
        return False

    def conflicts(points):
        cloth = points[t]
        hits = self_crossings(cloth, t, 1.e-8, moving=active, test=strict_crossing)
        i, j = crossing_pairs(cloth[active], skin).T if len(skin) else (np.array([],int),)*2
        ok = strict_crossing(cloth[active][i], skin[j])
        return set(map(tuple, hits)), set(zip(i[ok], j[ok]))

    a, b = conflicts(x)
    c, d = conflicts(y)
    return c <= a and d <= b


def bind(labels, groups, movement, folder):
    # Reuse an actual packed solve. Never introduce extra bone influences.
    rows = []
    for group in groups:
        keys = [int(v) if int(v) in movement else str(v) for v in labels[group]]
        if not all(k in movement for k in keys):
            return False
        rows.append(keys)
    path = folder/'skirt_groups.npz'
    if path.exists():
        with np.load(path) as stored:
            data = dict(stored)
        seams = data['groups'].copy()
        for group in groups:
            seams[np.isin(seams, labels[group])] = labels[group[0]]
        data['seam_groups'] = seams
        np.savez(path, **data)
    for keys in rows:
        for key in keys[1:]:
            movement[key] = movement[keys[0]].copy()
    return True

