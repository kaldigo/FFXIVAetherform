import numpy as np
from scipy.spatial import cKDTree
from v4_ring_contact import strict_crossing
from mesh_crossings import crossing_pairs

def detect(A,t=None):
    pairs=crossing_pairs(A,A,self_faces=t)
    i,j=pairs.T
    use=i<j
    i,j=i[use],j[use]
    return np.column_stack((i,j))[strict_crossing(A[i],A[j])]

def preserve(g, flat, skin, sheets, report=None):
    """Try local gap restoration without invalidating the coupled solve."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    registry.clear()
    tri = g['triangles']
    ids = np.flatnonzero(~skin)
    parent = g['sourceFace'][ids]
    source = g['sourcePosition']
    native = np.unique(parent)
    old = set(map(tuple, native[detect(source[native])]))
    unique = np.unique(np.sort(tri[ids], 1), axis=0, return_index=True)[1]
    faces = tri[ids[unique]]
    start = g['position']
    spacing = g['boundarySpacingVertex']
    weights = g['boundarySpacingWeight']
    offsets = g['boundarySpacingOffset']
    sheets_by_face = sheets[g['sourceFace']]
    if report is None:
        report = {}

    def audit(x):
        pairs = unique[detect(x[faces], faces)]
        if old and len(pairs):
            pairs = pairs[[tuple(sorted(p)) not in old for p in parent[pairs]]]
        return ids[pairs]

    def residual(x):
        delta = np.einsum('ni,nij->nj', weights, x[spacing]) - offsets
        return float(np.linalg.norm(delta, axis=1).max(initial=0))

    # A locked endpoint fixes the entire contact component. Propagating a
    # minimum blend first and resetting only the skin afterwards breaks joins.
    links = np.stack((np.repeat(spacing[:, 0], spacing.shape[1]-1),
                      spacing[:, 1:].ravel()))
    graph = coo_matrix((np.ones(links.shape[1]), tuple(links)), shape=(len(flat),)*2)
    count, component = connected_components(graph, directed=False)
    locked = np.unique(component[tri[skin]])
    alpha = np.ones(len(flat))
    current = start
    history = []
    def finish(result, reason):
        report.update(reason=reason, pairs=history, originalSpacingMm=residual(start),
                      finalSpacingMm=residual(result), changedVertices=int(np.count_nonzero(
                          np.any(result != start, axis=1))))
        print('Source gap result', report, flush=True)
        # A rejected trial must leave no trial-specific state in the next solve.
        if reason in ('clear', 'repaired'):
            register(tri, skin, g['sourceFace'], old)
        return result

    for step in range(9):
        pairs = audit(current)
        history.append(len(pairs))
        if not len(pairs):
            if current is start:
                return finish(start, 'clear')
            def area(x):
                a,b,c = x[tri].transpose(1,0,2)
                return np.cross(b-a, c-a)
            before = area(start)
            if np.any((np.linalg.norm(before,axis=1)>1e-10) &
                      (np.sum(before*area(current),axis=1)<=0)):
                return finish(start, 'orientation')
            return finish(current, 'repaired')
        if step == 8:
            return finish(start, 'iteration_limit')
        hit = np.unique(pairs)
        for sheet in np.unique(sheets_by_face[hit]):
            seed = np.unique(tri[hit[sheets_by_face[hit]==sheet]])
            region = np.unique(tri[sheets_by_face==sheet])
            d = cKDTree(flat[seed]).query(flat[region])[0]
            blend = np.clip(d/18., 0, 1)
            alpha[region] = np.minimum(alpha[region], blend*blend*(3-2*blend))
        fraction = np.ones(count)
        np.minimum.at(fraction, component, alpha)
        fraction[locked] = 1.
        alpha = fraction[component]
        candidate = start + (flat-start)*(1-alpha[:,None])
        if not np.isfinite(candidate).all():
            raise ValueError('Nonfinite source-gap candidate')
        if np.array_equal(candidate,current):
            return finish(start, 'stalled')
        if residual(candidate) > .002:
            return finish(start, 'spacing')
        current = candidate

registry={}
def register(tri,skin,parent,old):
    registry.clear()
    registry.update({tuple(row):int(i) for row,i in zip(tri[~skin],parent[~skin])})
    registry[None]=old

def exempt(tri,pairs,inherited):
    if not registry:return inherited
    for k,(a,b) in enumerate(pairs):
        i=registry.get(tuple(tri[a]))
        j=registry.get(tuple(tri[b]))
        if i is not None and j is not None:
            inherited[k]=tuple(sorted((i,j))) in registry[None]
    return inherited
