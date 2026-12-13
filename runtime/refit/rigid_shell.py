"""Conservative classification and rigid placement of independent ornament shells."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def detect(source, analysis):
    """Group by welded vanilla topology across charts before testing weights."""
    faces = source.position[source.triangles]
    points, index = np.unique(faces.reshape(-1, 3).round(3), axis=0, return_inverse=True)
    tris = index.reshape(-1, 3)
    edges = tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(points),)*2)
    _, component = connected_components(graph, directed=False)
    part = component[tris[:, 0]]
    labels = np.full(len(tris), -1)
    rows = {row['id']: row for row in analysis['zones']}
    for i, row in rows.items():
        labels[row['sourceFaces']] = i
    carriers = {i:tuple(g['parentMembers']) for g in analysis.get('nestedAssemblies',[]) for i in g['members']}
    result = []
    for k in np.unique(part):
        fs = np.flatnonzero(part == k)
        members = np.unique(labels[fs]).tolist()
        if -1 in members or any(not rows[i].get('carrier') for i in members):
            continue
        if any(len(rows[i]['sourceFaces']) != np.sum(labels[fs] == i) for i in members):
            continue
        parents = {carriers.get(i, (rows[i]['carrier']['zone'],))
                   for i in members}
        if len(parents) != 1 or set(members).intersection(next(iter(parents))):
            continue
        local = tris[fs]
        sides = local[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
        _, counts = np.unique(np.sort(sides,axis=1), axis=0, return_counts=True)
        if len(fs) < 4 or (counts != 2).any() or (sides[:,0]==sides[:,1]).any():
            continue
        weights = source.weights[fs].reshape(-1,source.weights.shape[-1])
        spread = float(.5*np.abs(weights-weights.mean(0)).sum(1).max())
        if spread > 1./255:
            continue
        result.append(dict(members=members, parents=list(next(iter(parents))),
                           vertices=int(len(np.unique(local))), faces=len(fs), weightSpread=spread))
    return result


def place(mesh, zones, item, position):
    from compare_af_bases import closest_surface
    from v4_overlap import face_zones
    from v4_local_contact import packed
    from v4_quality import first_cover, segments
    from v4_ring_contact import new_layer_pairs

    t = mesh['triangles']
    labels = face_zones(mesh,zones)
    part = np.isin(labels,item['members'])
    host = np.isin(labels,item['parents'])
    ids = np.unique(t[part])
    if not len(ids) or not host.any() or np.intersect1d(ids,t[~part]).size:
        return position, dict(skipped='missing geometry or shared attachment vertices')
    raw = np.zeros_like(position)
    raw[t] = mesh['sourceBarycentric'] @ mesh['sourcePosition'][mesh['sourceFace']]
    u, v = raw[ids], position[ids]
    a,_,b = np.linalg.svd((u-u.mean(0)).T @ (v-v.mean(0)))
    a[:,-1] *= np.linalg.det(a@b)
    fit = (u-u.mean(0)) @ (a@b) + v.mean(0)
    d, j, bary = closest_surface(u,raw[t[host]])
    offset = u - np.einsum('ij,ijk->ik',bary,raw[t[host][j]])
    direction = (offset / np.maximum(d[:,None],.001)).mean(0) @ (a@b)
    axis = np.argmax(abs(direction))
    if abs(direction[axis]) < .5:
        return position, dict(skipped='ambiguous outward direction',direction=direction.tolist())
    outward = direction/np.linalg.norm(direction)
    right = np.cross(outward, np.eye(3)[np.argmin(abs(outward))])
    right /= np.linalg.norm(right)
    view = np.array([right,np.cross(outward,right),outward])
    weld = np.unique(np.c_[mesh['flatPosition'],mesh['position']].round(4),
                     axis=0,return_inverse=True)[1][t]
    candidate = packed(position)
    minimum = min(float(d.min()),.5)
    for lift in np.arange(0.,4.01,.1):
        candidate[ids] = packed(fit + lift*view[2])
        gaps = closest_surface(candidate[ids],candidate[t[host]])[0]
        if gaps.min() < minimum - .001:
            continue
        cover,_ = first_cover(candidate[t[host]],candidate[ids],view)
        if np.isfinite(cover).any():
            continue
        hits = new_layer_pairs(candidate,t,weld,mesh['position'],mesh['position'],np.flatnonzero(part))
        if len(hits) and not part[hits].all():
            continue
        _,length = segments(candidate[t[hits[:,0]]],candidate[t[hits[:,1]]])
        if length.max(initial=0.) > .001:
            continue
        out = position.copy()
        out[ids] = candidate[ids]
        return out,dict(liftMm=float(lift),direction=view[2].tolist(),sourceMinMm=float(d.min()),
                        fittedMinMm=float(gaps.min()),internal=len(hits),maxLengthMm=float(length.max(initial=0.)))
    return position,dict(skipped='no clear pose')
