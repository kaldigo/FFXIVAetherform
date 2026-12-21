"""V4 seam closure and outward visibility audit on an adaptive fitted mesh."""
from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from v4_deformation import contact_surface, face_cross, positional_pairs, signed_samples
from v4_ring_contact import new_layer_pairs, samples_for


ANGLES = [(yaw, 0) for yaw in range(0, 360, 30)] + [
    (yaw, pitch) for pitch in (25, -25) for yaw in range(0, 360, 45)
]


def first_cover(vertices, points, rotation, tolerance=.025):
    """Return the nearest front blocker depth and source face for each point."""
    tri = vertices @ rotation.T
    sites = points @ rotation.T
    cover = np.full(len(sites), -np.inf)
    blockers = np.full(len(sites), -1, dtype=np.intp)
    if not len(sites) or not len(tri):
        return cover, blockers
    valid_sites = np.isfinite(sites).all(axis=1)
    if not valid_sites.all():
        # An invalid ray must not contaminate the bounds of the valid batch.
        # Preserve the scan semantics for its projected coordinates.
        cover[valid_sites], blockers[valid_sites] = first_cover(vertices, points[valid_sites], rotation, tolerance)
        return cover, blockers

    lower, upper = tri.min(axis=1), tri.max(axis=1)
    pixels = tri[:, :, :2]
    u, v = pixels[:, 0] - pixels[:, 2], pixels[:, 1] - pixels[:, 2]
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    epsilon = 1e-8
    faces = np.flatnonzero(
        (np.abs(determinant) > 1e-10)
        & (lower[:, :2] <= sites[:, :2].max(axis=0) + epsilon).all(axis=1)
        & (upper[:, :2] >= sites[:, :2].min(axis=0) - epsilon).all(axis=1)
        & (upper[:, 2] > sites[:, 2].min() + tolerance)
    )
    if not len(faces):
        return cover, blockers

    # Sort rays, then enumerate only the rays within each triangle's projected
    # interval. Use the axis with fewer candidates for this view.
    order_x = np.argsort(sites[:, 0], kind='stable')
    order_y = np.argsort(sites[:, 1], kind='stable')
    order = np.column_stack((order_x, order_y))
    sorted_sites = np.take_along_axis(sites[:, :2], order, axis=0)
    start = np.column_stack([
        np.searchsorted(sorted_sites[:, axis], np.nextafter(lower[faces, axis] - epsilon, -np.inf))
        for axis in (0, 1)
    ])
    end = np.column_stack([
        np.searchsorted(sorted_sites[:, axis], np.nextafter(upper[faces, axis] + epsilon, np.inf), side='right')
        for axis in (0, 1)
    ])
    counts = end - start
    axis = int(np.argmin(counts.sum(axis=0)))
    offsets = np.r_[0, np.cumsum(counts[:, axis])]
    hit_depth = cover.copy()
    best_face = np.full(len(sites), len(tri), dtype=np.intp)

    # A fixed pair budget bounds temporary memory even for densely packed rays.
    for begin in range(0, offsets[-1], 131072):
        pairs = np.arange(begin, min(begin + 131072, offsets[-1]))
        rows = np.searchsorted(offsets[1:], pairs, side='right')
        rays = order[start[rows, axis] + pairs - offsets[rows], axis]
        ids = faces[rows]
        xy = sites[rays, :2]
        z = sites[rays, 2] + tolerance
        possible = ((lower[ids, :2] <= xy + epsilon).all(axis=1)
                    & (upper[ids, :2] >= xy - epsilon).all(axis=1)
                    & (upper[ids, 2] > z))
        ids, rays, xy, z = ids[possible], rays[possible], xy[possible], z[possible]
        rel = xy - pixels[ids, 2]
        a = (rel[:, 0] * v[ids, 1] - rel[:, 1] * v[ids, 0]) / determinant[ids]
        b = (u[ids, 0] * rel[:, 1] - u[ids, 1] * rel[:, 0]) / determinant[ids]
        c = 1 - a - b
        zz = a * tri[ids, 0, 2] + b * tri[ids, 1, 2] + c * tri[ids, 2, 2]
        inside = (np.minimum(np.minimum(a, b), c) >= -epsilon) & (zz > z)
        rays, ids, zz = rays[inside], ids[inside], zz[inside]
        # Preserve the original lowest-index tie break for coincident faces.
        # Reset prior ties only for rays whose depth increased in this chunk.
        changed = np.unique(rays[zz > hit_depth[rays]])
        best_face[changed] = len(tri)
        np.maximum.at(hit_depth, rays, zz)
        tied = zz == hit_depth[rays]
        np.minimum.at(best_face, rays[tied], ids[tied])

    hit = best_face < len(tri)
    cover[hit] = hit_depth[hit] - sites[hit, 2]
    blockers[hit] = best_face[hit]
    return cover, blockers


def basis(yaw, pitch):
    yaw, pitch = np.deg2rad([yaw, pitch])
    return np.array([[-np.cos(yaw), 0, np.sin(yaw)],
                     [-np.sin(yaw)*np.sin(pitch), np.cos(pitch), -np.cos(yaw)*np.sin(pitch)],
                     [np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)]])


def sight(triangles, points):
    orientation=np.full(len(points),-1,dtype=int)
    # A segment can be seen from multiple cameras. Record one exact external ray.
    for i,view in enumerate(ANGLES):
        pending=np.flatnonzero(orientation<0)
        if not len(pending):
            break
        cover,_=first_cover(triangles,points[pending],basis(*view))
        orientation[pending[~np.isfinite(cover)]]=i
    return orientation


def edge_hits(first, other):
    start = first
    direction = np.roll(first, -1, axis=1) - first
    e1 = (other[:, 1] - other[:, 0])[:, None]
    e2 = (other[:, 2] - other[:, 0])[:, None]
    h = np.cross(direction, e2)
    determinant = np.sum(e1 * h, axis=2)
    valid = np.abs(determinant) > 1e-9
    inv = np.divide(1., determinant, where=valid, out=np.zeros_like(determinant))
    offset = start - other[:, :1]
    u = np.sum(offset * h, axis=2) * inv
    q = np.cross(offset, e1)
    v = np.sum(direction * q, axis=2) * inv
    t = np.sum(e2 * q, axis=2) * inv
    valid &= (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1. + 1e-7) & (t >= -1e-7) & (t <= 1. + 1e-7)
    return start + t[..., None] * direction, valid


def segments(left, right):
    if not len(left):
        return np.empty((0, 2, 3)), np.empty(0)
    a, va = edge_hits(left, right)
    b, vb = edge_hits(right, left)
    p = np.concatenate((a, b), axis=1)
    valid = np.concatenate((va, vb), axis=1)
    d = np.linalg.norm(p[:, :, None]-p[:, None], axis=-1)
    d = np.where(valid[:, :, None] & valid[:, None], d, -1.)
    flat = d.reshape(len(d), -1).argmax(axis=1)
    i, j = np.unravel_index(flat, d.shape[1:])
    index = np.arange(len(p))
    return np.stack((p[index, i], p[index, j]), axis=1), d[index, i, j]


def boundary_groups(data, triangles):
    edges=np.sort(triangles[:,[(0,1),(1,2),(2,0)]].reshape(-1,2),axis=1)
    unique,amount=np.unique(edges,axis=0,return_counts=True)
    edges=unique[amount==1]
    _,aliases=np.unique(data['flat'].round(4),axis=0,return_inverse=True)
    keys=aliases[edges]
    compare=keys[:,0]>keys[:,1]
    edges[compare]=edges[compare,::-1]
    keys[compare]=keys[compare,::-1]
    by_key=defaultdict(list)
    for key,e in zip(map(tuple,keys),edges):
        if key[0]!=key[1]:
            by_key[key].append(e)
    return by_key


def compute_seams(stock,fit):
    rest=stock['position']
    flat=stock['flatPosition']
    t=fit['triangles']
    links=[]
    for copies in boundary_groups(dict(position=rest,flat=flat),t).values():
        for i,left in enumerate(copies):
            for right in copies[i+1:]:
                if np.linalg.norm(rest[left]-rest[right],axis=1).max()<=.08:
                    links.extend(zip(left,right))
    authored=np.asarray(links,dtype=int).reshape(-1,2)
    exact=positional_pairs(rest,flat).indices.reshape(-1,2)
    exact=exact[np.linalg.norm(rest[exact[:,0]]-rest[exact[:,1]],axis=1)<1.e-5]
    links=np.vstack([authored,exact])
    _,aliases=connected_components(sparse.coo_matrix((np.ones(len(links)),(links[:,0],links[:,1])),shape=(len(rest),)*2),directed=False)
    owner,keys=np.unique(aliases,return_index=True,return_inverse=True)[1:]
    keys=keys.ravel()
    start=fit['position']
    positions=start[owner[keys]]+rest-rest[owner[keys]]
    return positions,(owner,keys,links)


def audit(fit, source, features, zones, atlas, *, with_addresses=False):
    """Count visible crossings and matching seam openings against this source."""
    positions = fit["position"]
    triangles = fit["triangles"]
    rest, flat = source["position"], source["flatPosition"]
    geometry = positions[triangles]
    moved = np.flatnonzero((np.linalg.norm(positions-rest, axis=1)[triangles] > .015).any(axis=1))
    weld_rest = source.get('auditWeldPosition', rest)
    welded = np.unique(np.c_[flat, weld_rest].round(4), axis=0, return_inverse=True)[1][triangles]
    crossings = new_layer_pairs(positions, triangles, welded, rest, rest, moved)
    lines, length = segments(geometry[crossings[:, 0]], geometry[crossings[:, 1]])
    native_roles = np.full(len(source["sourcePosition"]), "", dtype="U30")
    for zone in zones["zones"]:
        native_roles[zone["sourceFaces"]] = zone.get("effectiveModel", zone["model"])
    indices = fit["sourceFace"]
    face_roles = native_roles[indices]
    materials = features["materialRoles"]
    face_materials = np.asarray([materials[str(int(key))]["role"] for key in source["sourceMaterial"]])[indices]
    skin_faces = (face_materials == "skin") | (face_roles == "skin")
    cloth_faces = (face_materials == "cloth") & (face_roles != "skin")
    use = np.flatnonzero((length >= .5) & cloth_faces[crossings].any(axis=1))
    alpha = np.array([.15, .5, .85])[None, :, None]
    points = lines[use, 0, None]*(1-alpha) + lines[use, 1, None]*alpha
    exterior = use[(sight(geometry, points.reshape(-1, 3)).reshape(-1, 3) >= 0).any(axis=1)]
    skin_crossings = skin_faces[crossings[exterior]].any(axis=1)
    source_body = atlas["vanilla"]
    target_body = contact_surface(atlas)
    cloth = np.flatnonzero(cloth_faces)
    original_clearance = source_body.gap(flat[triangles[cloth]].mean(axis=1))
    final_clearance = signed_samples(geometry[cloth].mean(axis=1), target_body)
    near = cloth[(original_clearance >= -.75) & (final_clearance < 3.)]
    samples = samples_for(near, flat, triangles, source_body)
    body_probes = signed_samples(samples@positions, target_body)
    orientation = np.einsum("ij,ij->i", face_cross(rest, triangles),
                            face_cross(positions, triangles)) <= 0.

    matching = [(left, right) for copies in boundary_groups(dict(flat=flat), triangles).values()
                for i, left in enumerate(copies) for right in copies[i+1:]
                if np.linalg.norm(rest[left]-rest[right], axis=1).max() <= .08]
    seam = np.asarray(matching, dtype=int).reshape(-1, 2, 2)
    print('Flag locations',int(orientation.sum()),geometry[orientation].mean(1)[:6].round(1).tolist(),flush=True)
    source_gap = np.linalg.norm(rest[seam[:, 0]]-rest[seam[:, 1]], axis=2)
    current_gap = np.linalg.norm(positions[seam[:, 0]]-positions[seam[:, 1]], axis=2)
    growing = np.flatnonzero((current_gap-source_gap).max(axis=1) > .1)
    midpoint = positions[seam[growing]].mean(axis=1)
    open_seams = (sight(geometry, midpoint.reshape(-1, 3)).reshape(-1, 2) >= 0).any(axis=1)

    report = dict(exterior_cloth=int((~skin_crossings).sum()), exterior_skin=int(skin_crossings.sum()),
                  all_crossings=len(crossings), open_seams=int(open_seams.sum()),
                  orientation_flags=int(orientation.sum()), deepest_body_probe_mm=float(-body_probes.min(initial=0.)),
                  longest_exterior_cloth_mm=float(length[exterior[~skin_crossings]].max(initial=0.)))
    if with_addresses:
        addresses = dict(crossings=crossings, exterior=exterior, skin_faces=skin_faces, weld=welded,
                         orientation=orientation, body_centres=int(((original_clearance >= -.1) & (final_clearance < -.1)).sum()))
        return report, addresses
    return report
