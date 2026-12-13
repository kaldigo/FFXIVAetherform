"""V4 final native reduction. Each authored triangle is an independent patch."""
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from mesh_crossings import paired_intersections
from v4_local_contact import packed
from v4_ring_contact import strict_crossing


def _reduce(points, tri, attributes, locked):
    import garment_simplification
    engine = Path(garment_simplification.__file__).parent
    node = engine.parent / 'native/node.exe'
    script = engine / 'tools/density-reduction/simplify.mjs'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        points.astype('<f4').tofile(work/'positions.f32')
        tri.astype('<u4').tofile(work/'indices.u32')
        attributes.astype('<f4').tofile(work/'attributes.f32')
        locked.astype('u1').tofile(work/'locks.u8')
        settings = dict(targetTriangles=len(tri)//3, errorMm=.5, attributeWeights=[.5]*3+[10.]*2)
        (work/'input.json').write_text(json.dumps(settings))
        subprocess.run([str(node) if node.exists() else 'node', str(script), tmp],
                       check=True, timeout=30, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return np.fromfile(work/'indices-reduced.u32', '<u4').reshape(-1, 3)


def _boundary(tri):
    edges = tri[:, [[0,1], [1,2], [2,0]]].reshape(-1, 2).astype(np.int64)
    keys = (edges[:,0] << 32) | edges[:,1]
    if len(np.unique(keys)) != len(keys):
        raise ValueError('duplicate directed edge')
    return np.setdiff1d(keys, (edges[:,1] << 32) | edges[:,0])


def _conflicts(a, owner, b, other):
    # Test against both versions of every other patch, so a rollback is safe
    # even if its neighbour is retained. Bin by radius to bound the broad phase.
    # b ends with the proposed faces in the same order as a.
    labels = np.unique(b.reshape(-1,3), axis=0, return_inverse=True)[1].reshape(-1,3)
    centres = b.mean(1)
    radius = np.linalg.norm(b-centres[:,None], axis=2).max(1)
    bins = np.ceil(np.log2(np.maximum(radius, 1)))
    ca = a.mean(1)
    ra = np.linalg.norm(a-ca[:,None], axis=2).max(1)
    amin, amax, bmin, bmax = a.min(1), a.max(1), b.min(1), b.max(1)
    rejected = set()
    for level in np.unique(bins):
        ids = np.flatnonzero(bins == level)
        tree = cKDTree(centres[ids])
        reach = ra + radius[ids].max() + 1.e-8
        for start in range(0, len(a), 1024):
            rows = tree.query_ball_point(ca[start:start+1024], reach[start:start+1024])
            i = np.repeat(np.arange(start, start+len(rows)), [len(row) for row in rows])
            if not len(i):
                continue
            j = ids[np.concatenate(rows).astype(int)]
            keep = ((owner[i] != other[j]) & (amin[i] <= bmax[j]+1.e-8).all(1)
                    & (bmin[j] <= amax[i]+1.e-8).all(1))
            i, j = i[keep], j[keep]
            if len(i):
                shared = (labels[-len(a):][i,:,None] == labels[j,None,:]).any((1,2))
                hit = np.zeros(len(i), dtype=bool)
                if shared.any():
                    hit[shared] = strict_crossing(a[i[shared]], b[j[shared]])
                if (~shared).any():
                    hit[~shared] = paired_intersections(a[i[~shared]], b[j[~shared]], 1.e-8)
                rejected.update(owner[i[hit]].tolist())
    return list(rejected)


def _errors(points, bary, domain, tri, reduced):
    # Measure displacement at every removed vertex in authored face coordinates.
    missing = np.setdiff1d(tri, reduced)
    patches = domain[reduced[:,0]]
    counts = np.bincount(patches, minlength=domain.max()+1)
    starts = counts.cumsum()-counts
    order = patches.argsort()
    errors = np.zeros(len(counts))
    for start in range(0, len(missing), 512):
        vertices = missing[start:start+512]
        groups = domain[vertices]
        sizes = counts[groups]
        idx = np.repeat(np.arange(len(vertices)), sizes)
        faces = order[np.repeat(starts[groups]-sizes.cumsum()+sizes, sizes) + np.arange(len(idx))]
        dst = reduced[faces]
        weights = np.linalg.solve(bary[dst].transpose(0,2,1), bary[vertices[idx],:,None])[:,:,0]
        valid = (weights >= -1.e-8).all(1)
        errors[groups[~np.isin(np.arange(len(groups)), idx[valid])]] = np.inf
        q = np.einsum('ij,ijk->ik', weights[valid], points[dst[valid]])
        np.maximum.at(errors, groups[idx[valid]], np.linalg.norm(q-points[vertices[idx[valid]]], axis=1))
    return errors


def _simplify(draws, low, skin_parts, waist):
    fixed = [d for d in draws if any(f['corners'][0].get('fittingSkin') for f in d['faces'])]
    active = [d for d in draws if d['mesh'] not in {s['mesh'] for s in fixed}]
    rows = {f['id']: f for d in active for f in d['faces']}
    use = np.array(sorted(rows), dtype=int)
    if not len(use):
        return {}, {}
    t = low['triangles'][use]
    native = low['cornerNativeFace'][use]
    if np.any(native != native[:,:1]):
        raise ValueError('mixed native provenance')
    uv = low['uv'][use].reshape(-1,2)
    keys = np.column_stack((t.ravel(), native.ravel(), np.rint(uv*1.e7).astype(int)))
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    tri = inverse.reshape(-1,3)
    vertex = t.ravel()[first]
    domain = native.ravel()[first]
    bary = low['cornerNativeBarycentric'][use].reshape(-1,3)[first]
    points = low['position'][vertex]
    attributes = np.column_stack((low['normal'][use].reshape(-1,3)[first], uv[first]))
    boundary = _boundary(tri)
    locked = np.isin(vertex, vertex[boundary >> 32]) | (bary.min(1) < 1.e-8)
    # Protect the entire patch on either side of a skin join, even across
    # split vertex IDs or when the source skin was removed by replacement.
    skin = np.isin(low['sourcePart'], list(skin_parts))
    positions = low['position']
    protect = np.isin(low['sourceHighVertex'][vertex], list(waist))
    # Independent chart reduction must not choose different diagonals for
    # the two render sides of a single physical panel.
    from garment_topology import opposite_faces
    left, right, _ = opposite_faces(low['sourceHighVertex'][t], low['sourcePart'][use])
    if len(left):
        protect |= np.isin(domain, native[np.r_[left, right], 0])
    for side in (skin, ~skin):
        opposite = np.unique(low['triangles'][~side])
        if len(opposite):
            ids = np.flatnonzero(side[use[first//3]])
            protect[ids] |= cKDTree(positions[opposite]).query(points[ids], distance_upper_bound=.08)[0] < .08
    skin_tri = np.asarray([[c['positionMm'] for c in f['corners']]
                           for d in fixed for f in d['faces']]).reshape(-1,3,3)
    if len(skin_tri):
        protect |= cKDTree(skin_tri.reshape(-1,3)).query(points, distance_upper_bound=.08)[0] < .08
    locked |= np.isin(domain, domain[protect])
    if np.all(locked):
        return {}, {}
    reduced = _reduce(points, tri, attributes, locked)
    if (not len(reduced) or reduced.max() >= len(points)
            or not np.array_equal(_boundary(reduced), boundary)
            or not np.all(np.isin(np.flatnonzero(locked), reduced))):
        raise ValueError('protected topology changed')
    patch = domain[reduced[:,0]]
    if (domain[reduced] != patch[:,None]).any():
        raise ValueError('cross-patch collapse')
    invalid = np.union1d(patch[np.linalg.det(bary[reduced]) <= 1.e-10],
                         np.flatnonzero(np.bincount(native[:,0]) > 1024))
    if len(invalid):
        reduced = np.vstack((reduced[~np.isin(patch, invalid)], tri[np.isin(native[:,0], invalid)]))
        patch = domain[reduced[:,0]]
    before = np.bincount(native[:,0])
    after = np.bincount(patch, minlength=len(before))
    if (after > before).any() or ((before > 0) & (after == 0)).any():
        raise ValueError('invalid triangle counts by native face')
    errors = _errors(points, bary, domain, tri, reduced)
    accept = (after < before) & (errors <= .35)
    accept[domain[protect]] = False
    # Require a common positive projection for every old and new triangle
    # of a patch. This also excludes folds inside a single authored face.
    xyz = packed(points)
    def normals(index):
        a, b, c = xyz[index].transpose(1,0,2)
        return np.cross(b-a, c-a)
    original = normals(tri)
    axis = np.zeros((len(before),3))
    np.add.at(axis, native[:,0], original)
    for ids, n in ((native[:,0], original), (patch, normals(reduced))):
        dot = (n*axis[ids]).sum(1)
        accept[ids[dot <= .5*np.linalg.norm(n,axis=1)*np.linalg.norm(axis[ids],axis=1)]] = False

    def key(index):
        return [tuple(x) for x in np.sort(index, axis=1).tolist()]
    existing = dict(zip(key(tri), use.tolist()))
    previous = np.array([existing.get(k, -1) for k in key(reduced)])
    changed = (previous < 0) & accept[patch]
    new = xyz[reduced[changed]]
    conflicts = []
    if len(new):
        all_tri = np.concatenate((xyz[tri], packed(skin_tri), new))
        owners = np.r_[native[:,0], np.full(len(skin_tri), -1), patch[changed]]
        conflicts = _conflicts(new, patch[changed], all_tri, owners)
        if conflicts:
            accept[conflicts] = False

    # Only re-index existing corners. Preserve every retained corner's exact
    # native barycentrics, AF binding, weights provenance and UV channels.
    output = {d['mesh']: [] for d in active}
    spare = {}
    kept = set(previous.tolist())
    for face, owner in zip(use.tolist(), native[:,0].tolist()):
        if not accept[owner] or face in kept:
            output[low['sourcePart'][face]].append(rows[face])
        else:
            spare.setdefault(owner, []).append(face)
    for i in np.flatnonzero(changed & accept[patch]):
        face = spare[patch[i]].pop()
        corners = [rows[use[k//3]]['corners'][k%3] for k in first[reduced[i]]]
        output[low['sourcePart'][face]].append(dict(rows[face], corners=corners))
    for faces in output.values():
        faces.sort(key=lambda f: f['id'])
    return output, dict(replacementTriangles=len(skin_tri), protectedVertices=int(protect.sum()),
                        contactRollbacks=len(conflicts), reducedPatches=int(accept.sum()),
                        maxRemovedVertexErrorMm=float(errors[accept].max(initial=0)))


def simplify_export(payload, low, skin_parts, waist):
    start = perf_counter()
    draws = payload['meshes']
    before = sum(len(d['faces']) for d in draws)
    try:
        output, report = _simplify(draws, low, skin_parts, waist)
    except (OSError, subprocess.SubprocessError, ValueError, np.linalg.LinAlgError) as exc:
        output, report = {}, dict(skipped=str(exc))
    for d in draws:
        if d['mesh'] in output:
            d['faces'] = output[d['mesh']]
    return dict(report, inputTriangles=before, outputTriangles=sum(len(d['faces']) for d in draws),
                seconds=round(perf_counter()-start, 3))
