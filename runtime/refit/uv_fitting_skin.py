"""UV clipping and local contact correction of a fitting mesh. Requires Shapely 2.1 or later."""
import numpy as np
import shapely as sh
from compare_af_bases import closest_surface

def make_mask(uv):
    polys=sh.polygons(uv)
    return sh.union_all(polys[sh.area(polys)>1.e-14])

def polygons(g):
    if g.geom_type=='Polygon':
        if not g.is_empty and g.area>1e-15: yield g
    elif hasattr(g,'geoms'):
        for part in g.geoms: yield from polygons(part)

def clip_mask(chart,mask):
    # Return parent AF faces and corner barycentrics. AF chart and render
    # coordinates need not be identical. Keep intact cells untouched.
    af=sh.polygons(chart)
    sh.prepare(mask)
    inside=sh.covers(mask,af)
    partial=np.flatnonzero(~inside & sh.intersects(mask,af))
    out=[];parents=[];children=set()
    for i,g in zip(partial,sh.intersection(af[partial],mask)):
        for poly in polygons(g):
            for cell in sh.constrained_delaunay_triangles(poly).geoms:
                if cell.area<=1e-15:continue
                parents.append(i);children.add(i)
                out.append(np.asarray(cell.exterior.coords)[:3])
    idx=np.array(parents,int)
    bc=np.empty((0,3,3))
    if len(idx):
        q=chart[idx]
        basis=q[:,1:]-q[:,:1]
        v=(np.array(out)-q[:,:1])@np.linalg.inv(basis)
        bc=np.concatenate([1-v.sum(axis=2,keepdims=True),v],axis=2)
        reverse=np.linalg.det(bc)<0
        bc[reverse]=bc[reverse,::-1]
        if bc.min() < -1.e-6:raise ValueError('Outside parent')
    par=np.r_[np.flatnonzero(inside),idx]
    bary=np.concatenate([np.broadcast_to(np.eye(3),(inside.sum(),3,3)),bc])
    predicted=np.sum(sh.area(af[par])*np.linalg.det(bary))
    ref=np.sum(sh.area(af[inside]))+np.sum(sh.area(sh.intersection(af[partial],mask)))
    assert abs(predicted-ref)<1.e-9
    return par,bary,len(children)


def extend_from_prior(mask, safe, faces, chart, positions, cloth, pairs, prior):
    """Use the fitted native skin as local evidence across chart boundaries."""
    wide = mask.buffer(.319, quad_segs=3)
    candidates = np.flatnonzero(sh.intersects(faces, wide) & ~sh.covered_by(faces, safe))
    if not len(candidates):
        return safe
    distance = closest_surface(positions[candidates].mean(1), prior)[0]
    # A long triangle can straddle the boundary of the supported region.
    # Confirm borderline centroids against interior samples toward each corner.
    fringe = np.flatnonzero((distance >= 4.) & (distance < 5.))
    if len(fringe):
        tri = positions[candidates[fringe]]
        probes = (tri + tri.mean(1, keepdims=True)) * .5
        closest = closest_surface(probes.reshape(-1, 3), prior)[0].reshape(-1, 3)
        distance[fringe] = np.minimum(distance[fringe], closest.min(1))
    good = candidates[distance < 4.]
    if not len(good):
        return safe
    bridge = wide.intersection(sh.union_all(faces[good]).buffer(.0026, quad_segs=2))
    if len(pairs):
        # A coarse AF triangle may span the entire opening. Protect just the
        # intersection in chart space, falling back to the cell for uncertain hits.
        from v4_quality import segments
        cells, garments = pairs.T
        lines, length = segments(positions[cells], cloth[garments])
        valid = (length > 0) & np.isfinite(lines).all(axis=(1, 2))
        if not valid.all():
            bridge = bridge.difference(make_mask(chart[cells[~valid]]).buffer(.0006, quad_segs=2))
        if valid.any():
            surface = positions[cells[valid]]
            uv = chart[cells[valid]]
            basis = np.linalg.pinv(surface[:, 1:] - surface[:, :1])
            weights = (lines[valid] - surface[:, :1]) @ basis
            coords = uv[:, :1] + weights @ (uv[:, 1:] - uv[:, :1])
            # Keep the guard narrow across stretched chart cells (0.015 mm).
            scale = np.linalg.norm(np.linalg.pinv(uv[:, 1:] - uv[:, :1]) @
                                   (surface[:, 1:] - surface[:, :1]), axis=(1, 2))
            radius = np.clip(.015 / np.maximum(scale, 1.e-8), .000003, .00005)
            avoid = sh.buffer(sh.linestrings(coords), radius, quad_segs=2)
            bridge = bridge.difference(sh.union_all(avoid))
    # Across a UV seam the added patch can be connected in model space
    # while disjoint in the chart. Keep the 3D proximity test authoritative.
    return safe.union(bridge)


def _depth(triangles, rotation, origin, shape):
    """Orthographic nearest surface, one model millimetre per pixel."""
    q = triangles @ rotation - origin
    lo = np.maximum(np.floor(q[:, :, :2].min(1)).astype(int), 0)
    hi = np.minimum(np.ceil(q[:, :, :2].max(1)).astype(int), shape)
    ids = np.flatnonzero(((hi - lo) > 0).all(1))
    depth = np.full(shape[::-1], -np.inf)
    # Bound the temporary pixel arrays even for unusually long drape faces.
    sizes = hi[ids] - lo[ids]
    end = np.cumsum(sizes.prod(1))
    start = 0
    while start < len(ids):
        stop = np.searchsorted(end, end[start] + 131072, side='right')
        size = sizes[start:stop]
        count = size.prod(1)
        faces = ids[start:stop]
        start = stop
        j = np.repeat(np.arange(len(faces)), count)
        k = np.arange(len(j)) - np.repeat(count.cumsum() - count, count)
        x, y = lo[faces[j]].T
        x += k % size[j, 0]
        y += k // size[j, 0]
        a, b, c = q[faces].transpose(1, 0, 2)
        e, g = b - a, c - a
        det = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]
        valid = abs(det) > 1.e-10
        det[~valid] = 1.
        dx, dy = x + .5 - a[j, 0], y + .5 - a[j, 1]
        u = (dx * g[j, 1] - dy * g[j, 0]) / det[j]
        v = (dy * e[j, 0] - dx * e[j, 1]) / det[j]
        keep = valid[j] & (u >= 0) & (v >= 0) & (u + v <= 1.)
        z = a[j, 2] + e[j, 2] * u + g[j, 2] * v
        np.maximum.at(depth, (y[keep], x[keep]), z[keep])
    return depth


def _visible_changes(prior, cloth, skin):
    """Pair points on newly obscured cloth with the skin in front of it."""
    probes, front = [], []
    for angle in range(0, 360, 45):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        # Skin bounds suffice. Off-screen garment faces are clipped before rasterization.
        q = skin.reshape(-1, 3) @ r
        origin = np.r_[np.floor(q[:, :2].min(0)) - 1, 0.]
        shape = np.ceil(q[:, :2].max(0) - origin[:2] + 1).astype(int)
        if np.prod(shape) > 4_000_000:
            continue
        z = _depth(cloth, r, origin, shape)
        b = _depth(skin, r, origin, shape)
        changed = np.isfinite(z) & (b > z + .02)
        if not changed.any():
            continue
        a = _depth(prior, r, origin, shape)
        changed &= z > a
        if not changed.any():
            continue
        y, x = np.where(changed)
        probes.append((np.c_[x + .5, y + .5, z[changed]] + origin) @ r.T)
        front.append((np.c_[x + .5, y + .5, b[changed]] + origin) @ r.T)
    return probes, front


def _contact_fit(pos, prior, cloth, skin):
    """Keep the garment fixed. Move only free AF vertices supporting new occlusions."""
    from scipy import sparse
    from scipy.optimize import minimize

    probes, front = _visible_changes(prior, cloth, skin)
    empty = np.empty((0, 3))
    if not probes:
        return pos, empty
    points, cover = np.vstack(probes), np.vstack(front)
    distance, ids, bary = closest_surface(points, pos)
    face = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    normal = face / np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1.e-10)
    hit = np.einsum('ij,ijk->ik', bary, pos[ids])
    depth = ((hit - points) * normal[ids]).sum(1)

    # A long sight line can look like a deep penetration. Only trim an
    # overhang if the covering skin is also remote from the original surface.
    deep = cover[(depth > 1.8) & (distance > 1.8)]
    if len(deep):
        deep = deep[closest_surface(deep, prior)[0] > 5.]
    local = ((depth > .06) & (depth <= 2.2) & (distance <= 2.5)
             & (np.linalg.norm(cover - points, axis=1) < 6.))
    if not local.any():
        return pos, deep

    depth, ids, bary = depth[local], ids[local], bary[local]
    # Weld positions for the solve only. Keep the original corner attributes
    # and lock every open body edge, including the top/leg interface.
    nodes, index = np.unique(pos.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    t = index.reshape(-1, 3)
    e = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    free = np.setdiff1d(np.unique(t[ids]), np.unique(edges[counts == 1]))
    if not len(free):
        return pos, deep
    normals = np.zeros_like(nodes)
    for col in t.T:
        np.add.at(normals, col, face)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-10)

    # Smallest inward move satisfying the contact samples. Solving on AF
    # parents keeps both sides of a split edge on the same surface.
    rows = np.repeat(np.arange(len(ids)), 3)
    weights = sparse.csr_matrix((bary.ravel(), (rows, t[ids].ravel())),
                                shape=(len(ids), len(nodes)))[:, free]

    def objective(u):
        residual = np.minimum(weights @ u - depth - .005, 0.)
        return (u @ u + 200 * (residual @ residual),
                2 * u + 400 * (weights.T @ residual))

    cap = min(2.25, float(depth.max() + .08))
    result = minimize(objective, np.zeros(len(free)), jac=True, method='L-BFGS-B',
                      bounds=[(0., cap)] * len(free), options={'maxiter': 150})
    if not np.isfinite(result.x).all():
        return pos, deep
    shift = np.zeros(len(nodes))
    shift[free] = result.x
    adjusted = pos - (normals * shift[:, None])[t]
    after = np.cross(adjusted[:, 1] - adjusted[:, 0], adjusted[:, 2] - adjusted[:, 0])
    if np.any(((after * face).sum(1) <= 0) & ((face * face).sum(1) > 1.e-16)):
        return pos, deep
    return adjusted, deep


def _remove_flecks(positions, parent, bc, chart, mask):
    """Drop detached sub-pixel pieces created solely by UV expansion."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = bc @ positions[parent]
    _, inverse = np.unique(points.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    ids = inverse.reshape(-1, 3)
    edges = (ids.ravel(), np.roll(ids, 1, axis=1).ravel())
    graph = coo_matrix((np.ones(ids.size, bool), edges), shape=(int(ids.max()) + 1,) * 2)
    _, group = connected_components(graph, directed=False)
    label = group[ids[:, 0]]
    area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) * .5
    small = np.bincount(label, area) < .1
    if small.any():
        sel = small[label]
        uv = bc[sel] @ chart[parent[sel]]
        native = sh.intersects(sh.polygons(uv), mask)
        small[label[sel][native]] = False
        if small.any() and not small.all():
            return parent[~small[label]], bc[~small[label]]
    return parent, bc


def cut_fitting_skin(source_uv, chart, positions, normals, render_uv, cloth,
                     *, prior=None, removable=None, margin=.0015, loose_margin=.014, edge_margin=.001, clearance_mm=2.):
    """Inputs are per-corner arrays. Source UV and chart must be registered
    in the same unfolded skin space. Keep the render UV independent.
    Parent face and barycentric coordinates preserve attribute lineage.
    """
    if not len(source_uv) or not len(cloth):
        raise ValueError("Expected registered skin and fitted cloth")
    mask = make_mask(source_uv)
    faces = sh.polygons(chart)
    collar = mask.buffer(loose_margin, quad_segs=3)
    near = sh.intersects(faces, collar) & ~sh.covered_by(faces, mask)
    ids = np.flatnonzero(near)
    safe = mask.buffer(margin, quad_segs=3)
    has_prior = prior is not None and len(prior) > 0
    if len(ids) or has_prior:
        from mesh_crossings import crossing_pairs
        from v4_ring_contact import strict_crossing
        pairs = crossing_pairs(positions, cloth)
        if len(pairs):
            pairs = pairs[strict_crossing(positions[pairs[:, 0]], cloth[pairs[:, 1]])]
    if len(ids):
        probes = np.concatenate([positions[ids], positions[ids].mean(1)[:,None]], axis=1)
        points, inv = np.unique(probes.reshape(-1,3), axis=0, return_inverse=True)
        dist = closest_surface(points, cloth)[0][inv].reshape(-1,4)
        extend = sh.union_all(faces[ids[dist.max(1)>clearance_mm]])
        safe = safe.union(collar.intersection(extend.buffer(edge_margin, quad_segs=2)))
        # Retain extra skin under loose edges only where the fitting
        # surface does not cross the garment. Keep the smaller margin at contacts.
        extra = collar.intersection(extend.buffer(.005, quad_segs=2))
        if len(pairs):
            avoid = make_mask(chart[np.unique(pairs[:,0])]).buffer(.0006, quad_segs=2)
            extra = extra.difference(avoid)
        safe = safe.union(extra)
    if has_prior:
        safe = extend_from_prior(mask, safe, faces, chart, positions, cloth, pairs, prior)
    parent, bc, _ = clip_mask(chart, safe)
    if not len(parent) or not np.all(np.linalg.det(bc)>0):
        raise ValueError("Missing or reversed skin")
    fitted, deep = positions, []
    if has_prior and len(pairs):
        fitted, deep = _contact_fit(positions, prior, cloth, bc @ positions[parent])
    if len(deep):
        from scipy.spatial import cKDTree
        # Deep samples locate a problem region, not a hole to cut. A single
        # corner inside the search radius can otherwise remove a whole row
        # of exposed thigh below a hem. Require a strict garment intersection.
        cells = np.unique(pairs[:, 0])
        if removable is not None:
            # Hidden submeshes cannot be relied upon to cover a hole.
            cells = np.setdiff1d(cells, pairs[removable[pairs[:,1]],0])
        distance = cKDTree(deep).query(positions[cells].reshape(-1, 3))[0].reshape(-1, 3)
        nearby = cells[distance.min(1) < 18.]
        if len(nearby):
            separation = closest_surface(positions[nearby].mean(1), prior)[0]
            overhang = nearby[separation > 3.]
            if len(overhang):
                trimmed = safe.difference(sh.union_all(faces[overhang]))
                par, weights, _ = clip_mask(chart, trimmed)
                if len(par) and np.all(np.linalg.det(weights) > 0):
                    parent, bc = par, weights
    if has_prior:
        parent, bc = _remove_flecks(fitted, parent, bc, chart, mask)
    return dict(fitted=fitted, parent=parent, bary=bc, position=bc @ fitted[parent],
                normal=bc @ normals[parent], uv=bc @ render_uv[parent])
