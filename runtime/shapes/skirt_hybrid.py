"""Propagate the body-following blend in the analyzed skirt support direction."""
import json
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from compare_af_bases import closest_surface


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def field(points, tri, matches, strength, gate):
    n = len(points)
    i, j = np.asarray(matches, int).reshape(-1, 2).T
    count, alias = connected_components(csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    mass = np.bincount(alias)
    center = np.column_stack([np.bincount(alias, z)/mass for z in points.T])
    mean = np.bincount(alias, strength)/mass
    edges = np.stack([tri, tri[:, [1, 2, 0]]], axis=2).reshape(-1, 2)
    edges = edges[(edges >= 0).all(1)]
    edges = np.unique(np.sort(alias[edges], axis=1), axis=0)
    i, j = edges[edges[:, 0] != edges[:, 1]].T
    length = np.linalg.norm(center[i]-center[j], axis=1)
    graph = csr_matrix(((22/np.maximum(4, length))**2, (i, j)), shape=(count, count))
    graph = graph + graph.T
    laplace = diags(graph.sum(axis=1).A1) - graph
    value = mean
    previous = None
    for _ in range(4):
        stiffness = np.where(value < mean-1.e-6, 6., 1.)
        # An unchanged active set gives the identical system and RHS.
        if previous is not None and np.array_equal(stiffness, previous):
            break
        previous = stiffness
        value = spsolve(diags(stiffness)+laplace, stiffness*mean)
    gates = np.ones(count)
    np.minimum.at(gates, alias, gate)
    return (np.clip(value, 0, 1)*gates)[alias]


def coincident_driver(data):
    """A majority of direct source vertex addresses indicates a shared surface."""
    direct = (data["distance"] < .001) & (data["bary"].max(axis=1) > .9999)
    return np.count_nonzero(direct) * 2 > len(direct)


def propagate(data, live, valid, result):
    start = 0
    for end in data["ends"]:
        sl = slice(start, end)
        start = end
        child, host, bary = data["child"][sl], data["host"][sl], data["bary"][sl]
        # Structural supports have no transfer rows. Never suppress a free
        # drape just because its waistband has no active skirt weights.
        factor = smooth((30-data["distance"][sl])/20) * live[child]
        factor *= np.sum(bary * live[host], axis=1)
        # A second palette can refer to the same physical support. Its
        # bone columns cannot be read through this mesh's palette.
        factor *= valid[host].all(axis=1)
        goal = np.einsum("ij,ijk->ik", bary, result[host])
        result[child] += np.clip(factor[:, None], 0., 1.)*(goal-result[child])


def open_edge_fade(x, t):
    # Collapse reverse faces and weld position duplicates before finding slit edges.
    points, alias = np.unique(np.round(x, 3), axis=0, return_inverse=True)
    tri = np.unique(np.sort(alias.ravel()[t], axis=1), axis=0)
    edges, count = np.unique(tri[:, [[0,1],[1,2],[0,2]]].reshape(-1,2), axis=0, return_counts=True)
    free = edges[count == 1]
    delta = points[free[:,0]] - points[free[:,1]]
    vertical = np.abs(delta[:,1]) > .8*np.linalg.norm(delta, axis=1)
    if not vertical.any():
        return np.ones(len(x))
    anchors = points[np.unique(free[vertical])]
    # Fade on the shared field before propagation so lining follows the same correction.
    return smooth(cKDTree(anchors).query(x)[0] / 105.)

def _addresses(folder, mesh, x, t, weights, skirt):
    native = folder / "output/native"
    path = native / "skirt_links.npz"
    if not path.exists():
        return None
    with np.load(native/"skirt_groups.npz") as groups:
        delta = groups.get("flare_delta")
        mask = groups["meshes"] == mesh["id"]
        if not mask.any():
            return None
        _, flat = np.unique(groups["groups"], return_inverse=True)
        tri = flat.reshape(-1, 3)[mask]
        faces = groups["faces"][mask]
    order = json.loads((native/"native-report.json").read_bytes())["faceOrder"]
    emitted = np.array([r["face"] for r in order if r["mesh"] == mesh["id"]])
    if len(emitted) != len(t) or not np.array_equal(np.sort(faces), np.sort(emitted)):
        raise ValueError("Skirt support addresses changed in writer")
    render = t[np.argsort(emitted)[np.searchsorted(np.sort(emitted), faces)]]
    with np.load(path) as saved:
        data = dict(saved)
    source = data["source"]
    if delta is not None:
        data["flare_delta"] = delta
    count = len(source)
    index = np.full(count, -1, int)
    index[tri] = render
    valid = index >= 0
    pts, base = x[index], weights[index]
    live = valid & ~data["fixed"] & (pts[:, 1] < 1040) & (base[:, skirt].sum(1) > .001)
    # Avoid assigning another palette's weights to a shared boundary.
    if not mask.all():
        live[flat.reshape(-1, 3)[~mask]] = False
    return data, mask, tri, render, index, pts, base, live


def paired_field(x, tri, labels, facings, weights, live, body, pack):
    """Blend only free paired panels, then sample one packed carrier on each facing."""
    out = weights.copy()
    for a, b in sorted({(a, b) for a,b,_,_ in facings}):
        inner, outer = sorted((a,b), key=lambda k: np.count_nonzero(labels == k))
        reverse = [(k,h) for u,v,k,h in facings if (u,v)==(a,b)]
        if not all(any(h==side for k,h in reverse) for side in (inner,outer)):
            continue
        panel = tri[labels == outer]
        ref = np.unique(panel)
        if not len(ref):
            continue
        group = np.unique(tri[np.isin(labels, [inner,outer]+[k for k,h in reverse])])
        group = group[live[group]]
        if not len(group):
            continue
        distance = closest_surface(x[group], body)[0]
        tree = cKDTree(x[ref])
        # A continuous kernel avoids nearest-neighbour jumps on the hem.
        radius = 36.
        for block in range(0,len(group),512):
            ids = group[block:block+512]
            kernel = cKDTree(x[ids]).sparse_distance_matrix(tree, 2.8*radius, output_type="coo_matrix")
            kernel.data = np.exp(-.5*(kernel.data/radius)**2)
            kernel = kernel.tocsr()
            avg = (kernel@weights[ref])/np.maximum(kernel.sum(1).A,1.e-8)
            # Lateral panels must follow the spreading thighs. Preserve the
            # near-body solve there and share more motion across the free skirt.
            lateral = np.abs(x[ids,0])/np.maximum(1.,np.linalg.norm(x[ids][:,[0,2]],axis=1))
            side = smooth((lateral-.45)/.45)
            strength = np.clip((distance[block:block+512]-(10.+15.*side))/(25.+40.*side),0.,1.)
            strength *= np.clip((1040.-x[ids,1])/55.,0.,1.)
            strength *= np.clip((40.-tree.query(x[ids])[0])/20.,0.,1.)
            out[ids] = pack(weights[ids]+strength[:,None]*(avg-weights[ids]))
        for child,parent in [(inner,outer)]+reverse:
            target = tri[labels==parent]
            ids = np.setdiff1d(tri[labels==child],target)
            ids = ids[live[ids]]
            if not len(ids) or not len(target):
                continue
            d, f, bc = closest_surface(x[ids],x[target])
            goal = np.einsum("ij,ijk->ik",bc,out[target[f]])
            alpha = np.clip((18.-d)/10.,0.,1.)
            out[ids] = pack(out[ids]+alpha[:,None]*(goal-out[ids]))
    return out



def settle_lining(folder, mesh, x, t, weights, skirt, pack, body):
    """Sample the final carrier on its reverse facing, preserving the main solve."""
    support = _addresses(folder, mesh, x, t, weights, skirt)
    if support is None:
        return weights
    data, mask, tri, render, index, pts, base, live = support
    labels = data["labels"][mask]
    result = base.copy()
    changed = np.zeros(len(base), bool)
    for a, b, label, carrier in data.get("facings", ()):
        part = np.unique(tri[labels == label])
        panel = tri[labels == carrier]
        if not len(part) or not len(panel):
            continue
        sheets = np.unique(tri[np.isin(labels,[a,b])])
        free = np.setdiff1d(part, sheets)
        free = free[live[free] & ~changed[free]]
        if not len(free):
            continue
        d, f, bc = closest_surface(pts[free], pts[panel])
        blend = np.clip((4.-d)/2.,0.,1.)
        values = np.einsum('ij,ijk->ik',bc,base[panel[f]])
        result[free] = pack(base[free]+blend[:,None]*(values-base[free]))
        changed[free] = True
    if len(data.get("facings", ())):
        result = paired_field(pts, tri, labels, data["facings"], result, live, body, pack)
        changed |= np.any(result != base,axis=1)
    if not changed.any():
        return weights
    out = weights.copy()
    use = changed[tri]
    out[render[use]] = result[tri[use]]
    print("Paired lining motion", int(changed.sum()))
    return out


def apply(folder, mesh, x, t, weights, skirt, target, stock, pack, *, continuous_hem=False, partial=False):
    support = _addresses(folder, mesh, x, t, weights, skirt)
    if support is None:
        return weights
    data, mask, tri, render, index, pts, base, live = support
    count, source = len(base), data["source"]
    valid = index >= 0
    ids = np.flatnonzero(live)
    if not len(ids):
        return weights
    local = np.full(count, -1, int)
    local[ids] = np.arange(len(ids))
    # Sample motion support before the silhouette adjustment. Keep
    # clearance, render positions and attachment checks on the final fit.
    X = pts[ids]
    if "flare_delta" in data:
        X = X - data["flare_delta"][ids]
    body, faces, W = target
    d, f, bary = closest_surface(X, body[faces])
    goal = np.einsum("ij,ijk->ik", bary, W[faces[f]])
    mass = goal.sum(1)
    goal /= np.maximum(1.e-10, mass[:, None])
    gate = smooth((90-d)/40)*smooth((1040-X[:, 1])/40)*(mass > .99)
    old = closest_surface(source[ids], stock)[0]
    near = smooth((60-d)/55)
    strength = (near+.30*(1-near)*smooth((old-d)/25))*gate
    labels = data["labels"][mask]
    matches = []
    # Retain paired faces even if analysis folded identical sheets into
    # one support node. They share influence but keep separate UVs.
    for host, follower in data["pairs"]:
        h = np.unique(tri[labels == host])
        r = np.unique(tri[labels == follower])
        h, r = h[live[h]], r[live[r]]
        if not len(h) or not len(r):
            continue
        dist, j = cKDTree(source[h]).query(source[r])
        use = (dist <= 7) & (np.linalg.norm(pts[r]-pts[h[j]], axis=1) <= 12)
        matches.extend(zip(local[r[use]], local[h[j[use]]]))
    if not continuous_hem:
        fade = open_edge_fade(x,t)[index[ids]]
        gate *= .5 + .5 * fade if partial else fade
    alpha = field(X, local[tri], matches, strength, gate)
    if continuous_hem:
        # A continuous front spans both thighs. Increase support before
        # propagation so lining and trim share the same bounded blend.
        alpha = np.minimum(1., 1.5*alpha)
        # Either thigh can be the nearest face across a continuous hem.
        # Smooth that discontinuity before propagating to trim and lining.
        # Process small batches to bound memory on densely sampled panels.
        tree = cKDTree(X)
        softened = goal.copy()
        for start in range(0, len(X), 256):
            batch = slice(start, start+256)
            neighbours = cKDTree(X[batch]).sparse_distance_matrix(
                tree, 60., output_type="coo_matrix")
            neighbours.data = np.exp(-.5*(neighbours.data/24.)**2)*(mass[neighbours.col] > .99)
            total = np.asarray(neighbours.sum(axis=1))
            mean = (neighbours@goal)/np.maximum(1.e-9, total)
            softened[batch] += smooth(d[batch, None]/20.)*(total > 0)*(mean-goal[batch])
        goal = softened
    result = base.copy()
    result[ids] += alpha[:, None]*(goal-base[ids])
    # Auxiliary contacts are not evidence that an entire skirt shares a
    # driver. Respect the drape coverage decision, including its fallback.
    if len(data["pairs"]):
        if len(data["child"]) and coincident_driver(data):
            # The layers already follow the same support. Keep their existing
            # motion where no body transfer is applied.
            linked = result.copy()
            propagate(data, live, valid, linked)
            result[ids] += alpha[:, None]*(linked[ids]-result[ids])
        else:
            propagate(data, live, valid, result)
    out = weights.copy()
    result[ids] = pack(result[ids])
    use = live[tri]
    out[render[use]] = result[tri[use]]
    return out

