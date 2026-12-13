"""V4 surface deformation and source-relative body clearance probes."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

from compare_af_bases import closest_surface
from v4_body_rings import cosine_fade


PROBE_BARY = np.array([[1/3, 1/3, 1/3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])


def arap(rest, triangles, guide, seams, iterations=8, contour=None, strip_faces=None,
         contact=None, initial=None, pins=None):
    """Uniform edge ARAP with soft spatial guides and source seam offset constraints."""
    edges = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    ids = np.arange(len(edges))
    D = sparse.coo_matrix((np.tile([1., -1.], len(edges)),
                          (np.repeat(ids, 2), edges.ravel())), shape=(len(edges), len(rest))).tocsr()
    L = (D.T @ D).tocsc()
    guide_strength = 0.20 * np.maximum(L.diagonal(), 1)
    seam_strength = 120.
    system = L + sparse.diags(guide_strength) + seam_strength * (seams.T @ seams).tocsc()
    fixed_rhs = guide_strength[:, None] * guide + seam_strength * (seams.T @ (seams @ guide))
    if contour is not None:
        operator, target = contour
        system += (operator.T @ operator).tocsc()
        fixed_rhs += operator.T @ target
    strip = None
    if strip_faces is not None:
        native_edges = np.sort(triangles[strip_faces][:, [[0, 1], [1, 2], [2, 0]]]
                               .reshape(-1, 2), axis=1)
        keys = edges[:, 0]*len(rest)+edges[:, 1]
        rows = np.searchsorted(keys,np.unique(native_edges[:,0]*len(rest)+native_edges[:,1]))
        if len(rows):
            # Project the detected strip edges to their source lengths while
            # retaining their current directions. Cloth elsewhere uses ordinary ARAP.
            strip = D[rows]
            strip_lengths = np.linalg.norm(rest[edges[rows,0]]-rest[edges[rows,1]],axis=1)
            strip_weight = 16.
            system += strip_weight*(strip.T @ strip).tocsc()
    current = guide.copy() if initial is None else initial.copy()
    if contact is not None:
        sample, normal, minimum = contact
        penalty = 12.
        system += penalty * (sample.T @ sample).tocsc()

        def project(points):
            gap = minimum - np.einsum("ij,ij->i", points, normal)
            return points + np.maximum(gap, 0.)[:, None] * normal

        contact_points = project(sample @ current)
        dual = np.zeros_like(contact_points)
    if pins is not None and len(pins[0]):
        fixed, values = pins
        free = np.setdiff1d(np.arange(len(rest)), fixed)
        offset = system.tocsr()[free][:,fixed] @ values
        reduced = factorized(system.tocsr()[free][:,free].tocsc())
        def solve(rhs):
            result = np.empty_like(rhs)
            result[free] = reduced(rhs[free] - offset)
            result[fixed] = values
            return result
    else:
        solve = factorized(system)
    rest_edge = rest[a] - rest[b]
    changes = []
    for _ in range(iterations):
        edge = current[a] - current[b]
        covariance = np.zeros((len(rest), 3, 3))
        outer = rest_edge[:, :, None] * edge[:, None, :]
        np.add.at(covariance, a, outer)
        np.add.at(covariance, b, outer)
        U, _, Vh = np.linalg.svd(covariance)
        U[:, :, -1] *= np.where(np.linalg.det(U @ Vh) < 0, -1, 1)[:, None]
        rotation = U @ Vh
        desired = np.einsum("ei,eij->ej", rest_edge, (rotation[a] + rotation[b]) / 2)
        rhs = fixed_rhs + D.T @ desired
        if strip is not None:
            local = edge[rows]
            fixed_length = local * (strip_lengths/np.maximum(np.linalg.norm(local,axis=1),1e-12))[:,None]
            rhs += strip_weight*(strip.T @ fixed_length)
        if contact is not None:
            rhs += penalty * (sample.T @ (contact_points - dual))
        updated = solve(rhs)
        if contact is not None:
            points = sample @ updated
            # Split the cloth solve from projection onto the outward half-spaces.
            # The projection leaves the two tangential components free.
            contact_points = project(points + dual)
            dual += points - contact_points
        changes.append(float(np.linalg.norm(updated-current, axis=1).max()))
        current = updated
    return current, edges, changes


def face_cross(position, tri):
    p = position[tri]
    return np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])


def signed_samples(points, body):
    if not len(points):
        return np.empty(0)
    _, face, bc = closest_surface(points, body)
    hit = np.einsum("ni,nij->nj", bc, body[face])
    normal = np.cross(body[:, 1]-body[:, 0], body[:, 2]-body[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    return np.einsum("ni,ni->n", points-hit, normal[face])


def positional_pairs(rest, flat):
    """Keep coincident render copies coherent without welding disjoint surfaces."""
    _, first, group, count = np.unique(flat.round(4),axis=0,return_index=True,
                                        return_inverse=True,return_counts=True)
    a = np.flatnonzero(count[group] > 1)
    b = first[group[a]]
    valid = (a!=b)&(np.linalg.norm(rest[a]-rest[b],axis=1)<=.08)
    a,b = a[valid],b[valid]
    return sparse.coo_matrix((np.tile([1.,-1.],len(a)),(np.repeat(np.arange(len(a)),2),
        np.c_[a,b].ravel())),shape=(len(a),len(rest))).tocsr()


def normals(body):
    cross = np.cross(body[:, 1]-body[:, 0], body[:, 2]-body[:, 0])
    return cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)


def contact_surface(atlas):
    """Cache the complete AF collision mesh separately from paired ring vertices."""
    if "contactBody" not in atlas:
        body = atlas["targetPosition"][atlas["bodyTriangles"]]
        if "contactExtras" in atlas:
            body = np.concatenate((body, atlas["contactExtras"]))
        atlas["contactBody"] = body
    return atlas["contactBody"]


def surface(points, body, body_normals):
    distance, face, bary = closest_surface(points, body)
    hit = np.einsum("ij,ijk->ik", bary, body[face])
    normal = body_normals[face]
    gap = np.einsum("ij,ij->i", points-hit, normal)
    return distance, face, bary, hit, normal, gap


def local_outward_guide(rest, broad, source_body, target_body):
    x, y, z = rest.T
    # Fade the chest guide out before the shoulders, sleeve handoff, and loose coat.
    patch = (cosine_fade((abs(x)-115)/42) * cosine_fade((1155-y)/35)
             * cosine_fade((y-1295)/55) * cosine_fade((55-z)/35))
    ids = np.flatnonzero(patch > 0)
    distance, face, bary = closest_surface(rest[ids], source_body)
    # Interpolate normals across body triangles for a continuous guide. Contact
    # still uses actual target faces to enforce the clearance bound.
    _, aliases = np.unique(target_body.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    area_normal = np.cross(target_body[:, 1]-target_body[:, 0], target_body[:, 2]-target_body[:, 0])
    welded_normal = np.zeros((int(aliases.max())+1, 3))
    np.add.at(welded_normal, aliases, np.repeat(area_normal, 3, axis=0))
    welded_normal /= np.maximum(np.linalg.norm(welded_normal, axis=1, keepdims=True), 1e-12)
    normal = np.einsum("ij,ijk->ik", bary, welded_normal[aliases.reshape(-1, 3)[face]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    body_delta = np.einsum("ij,ijk->ik", bary, target_body[face]-source_body[face])
    deficit = np.einsum("ij,ij->i", body_delta-(broad-rest)[ids], normal)
    lift = np.maximum(deficit, 0.) * patch[ids] * cosine_fade((distance-4)/19)
    guide = broad.copy()
    guide[ids] += lift[:, None] * normal
    return guide, lift


def sample_operator(vertices, bary, count):
    rows = np.repeat(np.arange(len(vertices)), 3)
    return sparse.csr_matrix((bary.ravel(), (rows, vertices.ravel())),
                             shape=(len(vertices), count))
