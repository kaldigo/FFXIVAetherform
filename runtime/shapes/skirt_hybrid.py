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


def apply(folder, mesh, x, t, weights, skirt, target, stock, pack):
    native = folder / "output/native"
    path = native / "skirt_links.npz"
    if not path.exists():
        return weights
    with np.load(native/"skirt_groups.npz") as groups:
        mask = groups["meshes"] == mesh["id"]
        if not mask.any():
            return weights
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
    count = len(source)
    index = np.full(count, -1, int)
    index[tri] = render
    valid = index >= 0
    pts, base = x[index], weights[index]
    live = valid & ~data["fixed"] & (pts[:, 1] < 1040) & (base[:, skirt].sum(1) > .001)
    # Avoid assigning another palette's weights to a shared boundary.
    if not mask.all():
        live[flat.reshape(-1, 3)[~mask]] = False
    ids = np.flatnonzero(live)
    if not len(ids):
        return weights
    local = np.full(count, -1, int)
    local[ids] = np.arange(len(ids))
    X = pts[ids]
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
    alpha = field(X, local[tri], matches, strength, gate)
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
