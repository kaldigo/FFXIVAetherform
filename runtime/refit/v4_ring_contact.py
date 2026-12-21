"""V4 contact constraints for the ring and ARAP pass."""
import numpy as np
from scipy import sparse

from mesh_crossings import self_crossings
from v4_deformation import PROBE_BARY, arap, face_cross, normals, sample_operator, signed_samples, surface


def strict_crossing(a,b,tol=1e-7):
    result=np.zeros(len(a),bool)
    for first,other in [(a,b),(b,a)]:
        for i,j in [(0,1),(1,2),(2,0)]:
            start=first[:,i];direction=first[:,j]-start;e1=other[:,1]-other[:,0];e2=other[:,2]-other[:,0];h=np.cross(direction,e2);det=np.sum(e1*h,axis=1);valid=abs(det)>tol;inv=np.zeros(len(det));inv[valid]=1/det[valid];s=start-other[:,0];u=np.sum(s*h,axis=1)*inv;q=np.cross(s,e1);v=np.sum(direction*q,axis=1)*inv;where=np.sum(e2*q,axis=1)*inv
            result|=valid&(u>tol)&(v>tol)&(u+v<1-tol)&(where>tol)&(where<1-tol)
    return result


def new_layer_pairs(position, triangles, weld, reference, source, changed):
    tri = position[triangles]
    moving = np.zeros(len(tri), dtype=bool)
    moving[changed] = True
    # A strict interior segment hit already satisfies the inclusive test.
    # Cull shared vertices and stationary pairs before evaluating any edges.
    pairs = self_crossings(tri, weld, 1e-8, moving=moving, test=strict_crossing)
    prev = reference[triangles]
    rest = source[triangles]
    inherited = (strict_crossing(prev[pairs[:, 0]], prev[pairs[:, 1]]) |
                 strict_crossing(rest[pairs[:, 0]], rest[pairs[:, 1]]))
    from gap_trial import exempt
    return pairs[~exempt(triangles,pairs,inherited)]


def separating_axis(pair):
    a, b = pair
    ea, eb = np.roll(a, -1, axis=0)-a, np.roll(b, -1, axis=0)-b
    na, nb = np.cross(ea[0], ea[1]), np.cross(eb[0], eb[1])
    axes = np.vstack((na, nb, np.cross(ea[:, None], eb).reshape(-1, 3),
                      np.cross(na, ea), np.cross(nb, eb)))
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
    axes = np.vstack((axes, -axes))
    gap = (a@axes.T).min(axis=0) - (b@axes.T).max(axis=0)
    best = gap.argmax()
    return gap[best], axes[best]


def layer_contacts(pairs, triangles, reference, source, *, axes=None):
    """Preserve reference ordering with a separating plane for each crossed pair."""
    operators, directions, margins = [], [], []
    for fa, fb in pairs:
        first, second = triangles[fa], triangles[fb]
        # Reference and source are fixed for the duration of a contact
        # pass. Reuse only the plane, never the current intersection state.
        key = (fa, fb)
        if axes is not None and key in axes:
            gap, direction = axes[key]
        else:
            pair = [first, second]
            gap, direction = separating_axis(reference[pair])
            if gap < -1e-7:
                gap, direction = separating_axis(source[pair])
            if axes is not None:
                axes[key] = gap, direction
        if gap < -1e-7:
            continue
        operators.extend(zip(np.repeat(first, 3), np.tile(second, 3)))
        directions.extend([direction]*9)
        margins.extend([np.clip(gap, .005, .04)]*9)
    rows = np.repeat(np.arange(len(operators)), 2)
    sample = sparse.csr_matrix((np.tile([1.,-1.], len(operators)),
        (rows, np.asarray(operators, dtype=int).ravel())), shape=(len(operators), len(source)))
    return sample, np.asarray(directions).reshape(-1, 3), np.asarray(margins)


def orientation_contacts(ids, position, reference, triangles):
    """Hold the third corner on the source-oriented side of its opposite edge."""
    tri = triangles[ids]
    q = position[tri]
    edge = np.roll(q, -1, axis=1)-q
    first = np.linalg.norm(edge, axis=2).argmax(axis=1)
    order = (first[:,None] + np.arange(3)) % 3
    v = np.take_along_axis(tri, order, axis=1)
    direction = np.cross(reference[ids], edge[np.arange(len(ids)), first])
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    sample = sample_operator(v, np.tile([-.5, -.5, 1.], (len(v), 1)), len(position))
    return sample, direction, np.full(len(v), .15)


def samples_for(ids, rest, triangles, source):
    faces = triangles[ids]
    interior = sample_operator(np.repeat(faces, len(PROBE_BARY), axis=0),
                               np.tile(PROBE_BARY, (len(faces), 1)), len(rest))
    vertices = np.unique(faces)
    corners = sparse.csr_matrix((np.ones(len(vertices)), (np.arange(len(vertices)), vertices)),
                                shape=(len(vertices), len(rest)))
    samples = sparse.vstack((interior, corners), format='csr')
    gap,offset = source.classify(samples @ rest,record=True)
    keep = gap >= -.1
    rows = samples[keep]
    rows.allowed_depth = offset[keep]
    return rows


def limit_folds(previous, candidate, tri, axes, weld):
    """Backtrack only the folded part of a clearance step, including seam copies."""
    def signed(x):
        return np.einsum('ij,ij->i',axes,face_cross(x,tri))
    height = signed(previous)
    valid = height > 1.e-9
    delta = candidate - previous
    weights = np.ones(len(previous))
    group = np.zeros(len(previous),dtype=int)
    group[tri.ravel()] = weld.ravel()
    result = candidate
    for _ in range(12):
        bad = valid & (signed(result) < .04*height)
        if not bad.any():
            break
        # Reduce the step over a two-ring neighbourhood. Coincident seam
        # copies must use exactly the same fraction of the proposed move.
        influence = np.zeros(int(group.max())+1)
        influence[weld[bad]] = 1.
        for _ in range(2):
            value = .55*influence[weld].max(axis=1)
            for k in range(3):
                np.maximum.at(influence,weld[:,k],value)
        weights *= 1.-.55*influence[group]
        result = previous+weights[:,None]*delta
    return result


def clearance(rest, tri, guide, position, seams, contour, samples, target, weld, pins=None, protect_folds=False):
    source_normals, body_normals = normals(rest[tri]), normals(target)
    held = np.zeros(samples.shape[0], dtype=bool)
    layer, orientation = np.empty((0, 2), dtype=int), np.empty(0, dtype=int)
    rounds = []
    for _ in range(5):
        if samples.shape[0]:
            _, _, _, hit, directions, gaps = surface(samples @ position, target, body_normals)
            gaps += samples.allowed_depth
            hit -= samples.allowed_depth[:,None]*directions
            held |= gaps < .45
            body = (samples[held], directions[held], np.einsum('ij,ij->i', hit[held], directions[held]) + .14)
        else:
            gaps = np.empty(0)
            body = (samples, np.empty((0, 3)), gaps)
        moved = np.flatnonzero((np.linalg.norm(position-rest, axis=1)[tri] > .015).any(axis=1))
        pairs = new_layer_pairs(position, tri, weld, rest, rest, moved)
        flags = np.flatnonzero(np.einsum('ij,ij->i', source_normals, face_cross(position, tri)) <= 0)
        rounds.append({'body': int((gaps < -.1).sum()), 'crossing_pairs': len(pairs), 'orientation': len(flags)})
        if not ((gaps < -.1).any() or len(pairs) or len(flags)):
            break
        layer = np.unique(np.vstack((layer, pairs)), axis=0)
        orientation = np.union1d(orientation, flags)
        contacts = (body, layer_contacts(layer, tri, rest, rest),
                    orientation_contacts(orientation, position, source_normals, tri))
        system = (sparse.vstack([c[0] for c in contacts], format='csr'),
                  np.vstack([c[1] for c in contacts]), np.concatenate([c[2] for c in contacts]))
        previous = position
        position, _, _ = arap(rest, tri, guide, seams, pins=pins, contour=contour,
                              contact=system, initial=position, iterations=24)
        if protect_folds:
            position = limit_folds(previous, position, tri, source_normals, weld)
    return position, rounds
