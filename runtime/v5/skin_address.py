import numpy as np
from scipy.spatial import cKDTree


def reseat(source, triangles, pin, body, face, bc, hit):
    """Slide a folded, fully sewn cell on the limb before locking its supports."""
    from orientation import normal, length, unit, dot
    from v4_deformation import normals, surface

    ids = np.full(len(source), -1, int)
    ids[pin] = np.arange(len(pin))
    sewn = triangles[(ids[triangles] >= 0).all(1)]
    if not len(sewn):
        return 0
    t = ids[sewn]
    stock = normal(source[sewn])
    n = unit(stock)

    def areas(x):
        return dot(normal(x[t]), n)

    previous = areas(hit)
    bad = np.flatnonzero((previous < 0) & (length(stock) > 0.01))
    if not len(bad):
        return 0
    # A chart seam must keep the same support on both sides. Search
    # along the area gradient, projecting each trial onto the actual limb.
    _, group = np.unique(source[pin].round(6), axis=0, return_inverse=True)
    group = group.ravel()
    bn = normals(body)
    moved = 0
    steps = np.array([.25, .5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 5., 6.])
    for i in bad[:16]:
        if previous[i] >= 0:
            continue
        x = hit[t[i]]
        grad = unit(np.cross(x[[1, 2, 0]] - x[[2, 0, 1]], n[i]))
        proposed = (x[None] + grad[None] * steps[:, None, None]).reshape(-1, 3)
        _, f, uv, points, _, _ = surface(proposed, body, bn)
        limit = min(0.08 * length(stock[i]), 0.05 * length(x - x[[1, 2, 0]]).max())
        distance = length(points - np.tile(x, (len(steps), 1)))
        for k in np.argsort(distance, kind="stable"):
            if distance[k] > steps[-1]:
                break
            same = group == group[t[i, k % 3]]
            candidate = hit.copy()
            candidate[same] = points[k]
            area = areas(candidate)
            if area[i] <= limit or np.any(area < np.minimum(previous, .2 * previous) - 1.e-8):
                continue
            face[same], bc[same], hit[same] = f[k], uv[k], points[k]
            previous = area
            moved += 1
            break
    return moved


def on_patch(patch, proposed, tolerance=0.01):
    """Return the joint face and barycentrics in the retained chart."""
    from v4_skin_export import closest_surface

    faces, bc, tri = patch
    distance, cell, on_face = closest_surface(proposed, bc @ tri)
    take = np.flatnonzero(distance > tolerance)
    if not len(take):
        return None
    rows = cell[take]
    bary = np.einsum("ij,ijk->ik", on_face[take], bc[rows])
    point = np.einsum("ij,ijk->ik", bary, tri[rows])
    return take, faces[rows], bary, point, distance[take]


def addresses(d, e, b, source, proposed, domain=False, margin=0.0015, store=None):
    from independent import bank, skin_uv, project_uv, get

    # Work from the original skin cut, in the same unfolded chart used by
    # the writer. A nearest point in the posed body can be on another limb.
    pieces = [m for m in bank.mesh(d / "snapshot.json") if m.skin]
    if not pieces or not len(source):
        return None
    positions = np.concatenate([m.x[m.t] for m in pieces])
    chart = skin_uv(np.concatenate([m.uv[m.t] for m in pieces]), positions, "ffxiv-mirrored-skin")
    atlas = np.load(get(e["profile"]) / "atlas.npz")
    slot = "top" if e["slot"] == "_top" else "legs"
    use = np.flatnonzero(atlas["bodyRegion"] == slot)
    uv = atlas["alignedUv"][use]
    if domain:
        # Only constrain a point that would actually leave the guaranteed
        # skin patch. Sliding along a retained surface is often intentional.
        from uv_fitting_skin import clip_mask, make_mask

        parent, bc, _ = clip_mask(uv, make_mask(chart).buffer(margin, quad_segs=3))
        if not len(parent):
            raise ValueError("Empty native skin patch")
        tri = b["x"][b["t"][use[parent]]]
        patch = (use[parent], bc, tri)
        if store is not None:
            store["skinPatch"] = patch
        return on_patch(patch, proposed)
    xyz = positions.reshape(-1, 3)
    chart = chart.reshape(-1, 2)
    # Include all UV aliases of a shared point. Prefer an on-chart solution
    # before comparing geometric distances to the existing ring prediction.
    links = cKDTree(source).sparse_distance_matrix(cKDTree(xyz), 0.03, output_type="coo_matrix")
    if not links.nnz:
        return None
    row, idx = links.row, links.col
    values, inv = np.unique(chart[idx], axis=0, return_inverse=True)
    face, bc = project_uv(values, uv)
    miss = np.linalg.norm(np.einsum("ij,ijk->ik", bc, uv[face]) - values, axis=1)
    face = use[face]
    inv = inv.ravel()
    t = b["t"][face]
    pos = np.einsum("ij,ijk->ik", bc, b["x"][t])
    distance = np.linalg.norm(pos[inv] - proposed[row], axis=1)
    keep = miss[inv] <= 0.001
    # An out-of-domain chart is not permission to move a pin across
    # the body. Keep those rows explicit in the diagnostic.
    if not keep.any():
        return None
    choices = np.flatnonzero(keep)
    order = choices[np.lexsort((idx[keep], distance[keep], np.round(miss[inv[keep]], 7), row[keep]))]
    take = order[np.unique(row[order], return_index=True)[1]]
    ix = inv[take]
    return row[take], face[ix], bc[ix], pos[ix], distance[take]
