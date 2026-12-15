"""V4 drape driven by supports and shared source-sheet addresses."""
from copy import deepcopy
from itertools import product

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from compare_af_bases import closest_surface
from reference_surface import areas
from zone_constraints import compile_constraints
from zone_solve import polar, solve, triangle_frames
from v4_body_rings import cosine_fade
from v4_deformation import face_cross, normals, positional_pairs, signed_samples, surface
from v4_ring_contact import layer_contacts, new_layer_pairs, orientation_contacts, samples_for


def coherent_motion(mesh, fitted, draped, anchors, spacing=15.):
    """Carry adjacent cloth layers through one spatial field of drape offsets."""
    origin = fitted.min(axis=0) - 3*spacing
    coordinates = (fitted-origin)/spacing
    cells = np.rint(coordinates).astype(int)
    shape = tuple(cells.max(axis=0) + 4)
    index = np.ravel_multi_index(cells.T, shape)
    tri = mesh["triangles"]
    mass = np.bincount(tri.ravel(), np.repeat(areas(mesh["position"][tri])/3, 3),
                       minlength=len(fitted))
    weight = np.bincount(index, mass, minlength=np.prod(shape)).reshape(shape)
    weight = gaussian_filter(weight, 1., mode="constant")
    samples = map_coordinates(weight, coordinates.T, order=1)
    motion = np.zeros_like(fitted)
    for axis in range(3):
        value = np.bincount(index, mass*(draped[:,axis]-fitted[:,axis]),
                            minlength=weight.size).reshape(shape)
        blend = map_coordinates(gaussian_filter(value, 1., mode="constant"), coordinates.T, order=1)
        motion[:,axis] = np.divide(blend, samples, out=np.zeros(len(fitted)), where=samples > 1e-12)
    if anchors.any():
        distance, _ = cKDTree(fitted[anchors]).query(fitted)
        motion *= (1.-cosine_fade(distance/(2*spacing)))[:, None]
    return fitted + motion


def hanging_zones(mesh, analysis, graph):
    """Select independent hanging sheets and their analyzed carried details."""
    points = mesh["position"]
    triangles = mesh["triangles"]
    zones = analysis["zones"]
    hanging = set()
    for zone in zones:
        if (zone.get("effectiveModel", zone["model"]) != "supported-sheet" or zone.get("carrier")
                or zone["models"].get("formedSupportedPanel")):
            continue
        zid = zone["id"]
        roots = graph["roots"][zid]
        vertices = np.unique(triangles[graph["faceZone"] == zid])
        if not len(roots) or not len(vertices):
            continue
        height = points[vertices, 1]
        span = np.ptp(height)
        # Same top-supported extent criterion used by the earlier automatic
        # construction routing. A supported patch on a fitted shell stays fitted.
        root_fraction = (np.median(points[roots, 1])-height.min())/max(span, 1e-6)
        evidence = zone["models"].get("evidence", {})
        if span > 1e-6 and root_fraction >= .65 and evidence.get("clothArticulationMass", 0.) > .5:
            hanging.add(zid)
    selected = set(hanging)
    for zid in graph["order"]:
        carrier = zones[zid].get("carrier", {})
        if carrier.get("zone") in selected:
            selected.add(zid)
    return sorted(hanging), sorted(selected)


def route_compiled(mesh, fitted, analysis, graph, *, blend_layers=True):
    """Evaluate the same drape policy on an already compiled garment graph."""
    hanging, selected = hanging_zones(mesh, analysis, graph)
    faces = np.isin(graph["faceZone"], selected)
    triangles = mesh["triangles"]
    fixed = np.zeros(len(fitted), dtype=bool)
    fixed[np.unique(triangles[~faces])] = True
    # The garment uses the same bind pose on both bodies. The original
    # zone solver estimates the assembly motion from the fitted supports.
    rotation = np.broadcast_to(np.eye(3), (len(fitted), 3, 3))
    draped, report = solve(mesh["position"], triangles, fitted, rotation, fixed, analysis, graph)
    if not np.array_equal(draped[fixed], fitted[fixed]):
        raise ValueError("Drape changed an external support or a protected fitted region")
    active = np.zeros(len(fitted), dtype=bool)
    active[np.unique(triangles[faces])] = True
    skin_zone = [z["id"] for z in analysis["zones"] if z.get("effectiveModel",z["model"]) == "skin"]
    anchors = active & fixed
    protected = anchors.copy()
    protected[np.unique(triangles[np.isin(graph["faceZone"],skin_zone)])] = True
    target = coherent_motion(mesh, fitted, draped, protected) if blend_layers else draped
    if not np.array_equal(target[protected], fitted[protected]):
        raise ValueError("Shared drape motion changed a support or a skin anchor")
    moved = np.linalg.norm(target-fitted, axis=1) > 1e-8
    moving_faces = moved[triangles].any(axis=1)
    report.update(hangingZones=hanging, routedZones=selected, routedFaces=int(faces.sum()),
                  freeVertices=int((active & ~fixed).sum()), externalSupportVertices=int(anchors.sum()),
                  sharedMotionVertices=int(moved.sum()), sharedMotionFaces=int(moving_faces.sum()))
    return target, moving_faces, protected, report


def grid_for(position, anchors, spacing=24.):
    """Map the complete garment to trilinear control points in its fitted space."""
    origin = position.min(axis=0) - 3*spacing
    p = (position-origin)/spacing
    base = np.floor(p).astype(int)
    fraction = p-base
    corners = np.array(list(product((0, 1), repeat=3)))
    shape = tuple(base.max(axis=0)+5)
    ids = np.ravel_multi_index((base[:, None]+corners).reshape(-1, 3).T, shape)
    weights = np.prod(np.where(corners, fraction[:, None], 1-fraction[:, None]), axis=2)
    if anchors.any():
        distance, _ = cKDTree(position[anchors]).query(position)
        weights *= (1.-cosine_fade(distance/(1.5*spacing)))[:, None]
    basis = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(len(position)), 8), ids)),
                              shape=(len(position), int(np.prod(shape))))
    basis.eliminate_zeros()
    return basis, shape


def active_grid(rows, shape):
    """Keep correction degrees of freedom near contact, with zero far-field motion."""
    seed = np.array(np.unravel_index(np.unique(rows.indices), shape)).T
    shell = np.array(list(product(range(-2, 3), repeat=3)))
    cells = np.unique((seed[:, None]+shell).reshape(-1, 3), axis=0)
    cells = cells[np.all((cells >= 0) & (cells < np.array(shape)), axis=1)]
    ids = np.ravel_multi_index(cells.T, shape)
    address = np.full(int(np.prod(shape)), -1, dtype=int)
    address[ids] = np.arange(len(ids))
    left, right = [], []
    for step in np.eye(3, dtype=int):
        neighbor = cells+step
        inside = np.all(neighbor < np.array(shape), axis=1)
        other = address[np.ravel_multi_index(neighbor[inside].T, shape)]
        left.extend(np.flatnonzero(inside)[other>=0])
        right.extend(other[other>=0])
    adjacency = sparse.csr_matrix((np.ones(2*len(left)), (left+right,right+left)),
                                  shape=(len(ids), len(ids)))
    # Six-neighbor regularizer with the unused exterior held at zero.
    energy = 6.2*sparse.eye(len(ids),format="csc")-adjacency
    return ids, energy


def project_field(basis, shape, samples, direction, minimum, proposed):
    """Minimum smooth field correction under normal-space contact constraints."""
    rows = (samples@basis).tocsr()
    rows.eliminate_zeros()
    flexible = np.diff(rows.indptr)>0
    if not flexible.any():
        return proposed.copy()
    rows = rows[flexible]
    direction, minimum = direction[flexible], minimum[flexible]
    target = minimum - np.einsum("ij,ij->i", (samples@proposed)[flexible], direction)
    ids, energy = active_grid(rows, shape)
    operator = rows[:,ids].tocsr()
    rho = 7.
    solve = factorized((energy + rho*(operator.T@operator)).tocsc())
    dual = np.zeros((len(target), 3))

    def project(q):
        deficit = target - np.einsum("ij,ij->i", q, direction)
        return q + np.maximum(deficit, 0.)[:, None]*direction

    auxiliary = project(dual)
    grid = np.zeros((len(ids),3))
    for count in range(240):
        updated = solve(rho*(operator.T@(auxiliary-dual)))
        points = operator@updated
        auxiliary = project(points+dual)
        dual += points-auxiliary
        if (count >= 15 and np.max(np.linalg.norm(points-auxiliary,axis=1)) < .015
                and np.max(np.linalg.norm(updated-grid,axis=1)) < .003):
            grid = updated
            break
        grid = updated
    return proposed + basis[:,ids]@grid


def solve_drape_contacts(reference, proposed, anchors, triangles, weld, rest, samples, body, rounds):
    basis, shape = grid_for(reference, anchors)
    body_normals = normals(body)
    source_normals = normals(rest[triangles])
    result = proposed.copy()
    held_body = np.zeros(samples.shape[0],bool)
    held_pairs = np.empty((0,2),int)
    held_orientation = np.empty(0,int)
    for step in range(6):
        _, _, _, hit, norm, gap = surface(samples@result, body, body_normals)
        gap += samples.allowed_depth
        hit -= samples.allowed_depth[:,None]*norm
        body_hits = gap < -.1
        changed = np.flatnonzero((np.linalg.norm(result-reference,axis=1)[triangles]>.015).any(axis=1))
        crossings = new_layer_pairs(result, triangles, weld, reference, rest, changed)
        orientation = np.flatnonzero(np.einsum("ij,ij->i", source_normals,
                                              face_cross(result, triangles))<=0)
        held_body |= gap < .45
        held_pairs = np.unique(np.vstack((held_pairs, crossings)), axis=0)
        held_orientation = np.union1d(held_orientation, orientation)
        rounds.append(dict(body_overlap=int(body_hits.sum()),layer_crossings=len(crossings),
                           orientation_flags=len(orientation),layer_pairs_held=len(held_pairs)))
        print("Shared drape round",step,rounds[-1],flush=True)
        if not(body_hits.any() or len(crossings) or len(orientation)):
            break
        body_contact = (samples[held_body], norm[held_body],
                        np.einsum("ij,ij->i", hit[held_body], norm[held_body])+.16)
        layer_contact = layer_contacts(held_pairs, triangles, reference, rest)
        area_contact = orientation_contacts(held_orientation, result, source_normals, triangles)
        sets = (body_contact,layer_contact,area_contact)
        sample = sparse.vstack([c[0] for c in sets],format="csr")
        direction = np.vstack([c[1] for c in sets])
        minimum = np.concatenate([c[2] for c in sets])
        result = project_field(basis, shape, sample, direction, minimum, proposed)
    return result


def sample_sheet(native, ids):
    mesh = native[ids]
    mass = areas(mesh)
    # Allocate probes by area so a tessellated ornament cannot outweigh the
    # broad cloth it sits on. Use a fixed sequence for deterministic binding.
    rng = np.random.default_rng(6043)
    faces = rng.choice(len(mesh), size=384, p=mass/mass.sum())
    bary = rng.dirichlet(np.ones(3), size=len(faces))
    return np.einsum('ni,nij->nj', bary, mesh[faces]), normals(mesh[faces]), float(mass.sum())


def close_fraction(points, point_normals, other):
    distance, face, _ = closest_surface(points, other)
    agreement = np.einsum('ij,ij->i', point_normals, normals(other[face]))
    return float(((distance <= 3.) & (agreement < -.7)).mean()), float(np.percentile(distance, 95))


def find_pairs(native, analysis):
    sheets = {}
    independent = set()
    for zone in analysis['zones']:
        role = zone.get('effectiveModel', zone['model'])
        if role != 'supported-sheet' or zone['models'].get('formedSupportedPanel'):
            continue
        sheets.setdefault(zone['sheet'], []).append(zone)
        if zone['model'] == 'supported-sheet' and not zone.get('carrier'):
            body = native[zone['sourceFaces']]
            support = np.asarray(zone['support']['points'])
            height = np.ptp(body[..., 1])
            if len(support) and height > 0 and (np.median(support[:, 1])-body[..., 1].min())/height >= .55:
                independent.add(zone['sheet'])

    geometry = {}
    for sheet, zones in sheets.items():
        faces = native[[f for zone in zones for f in zone['sourceFaces']]]
        if sheet in independent and areas(faces).sum() >= 10000.:
            geometry[sheet] = faces

    samples = {sheet: sample_sheet(faces, np.arange(len(faces))) for sheet, faces in geometry.items()}
    candidates = []
    for follower, (points, directions, area) in samples.items():
        for host, (_, _, host_area) in samples.items():
            if host_area <= area:
                continue
            distance = np.maximum(np.maximum(points.min(0)-geometry[host].max((0, 1)),
                                             geometry[host].min((0, 1))-points.max(0)), 0.)
            if np.linalg.norm(distance) > 3.:
                continue
            coverage, p95 = close_fraction(points, directions, geometry[host])
            if coverage >= .7 and p95 <= 30.:
                candidates.append(dict(host_sheet=host, follower_sheet=follower,
                                       host_zones=[z['id'] for z in sheets[host]],
                                       follower_zones=[z['id'] for z in sheets[follower]],
                                       close_opposing_fraction=coverage, p95_attachment_distance_mm=p95,
                                       follower_area_mm2=area))
    chosen, used = [], set()
    for pair in sorted(candidates, key=lambda p: p['follower_area_mm2']*p['close_opposing_fraction'], reverse=True):
        members = {pair['host_sheet'], pair['follower_sheet']}
        if not used & members:
            chosen.append(pair)
            used.update(members)
    return chosen


class SharedPanel:
    """Embed the second sheet on the driver while keeping its vanilla offsets."""

    def __init__(self, mesh, face_zone, neutral_gap, groups):
        self.triangles = mesh['triangles']
        flat = mesh['flatPosition']
        follower_zones = [zone for group in groups for zone in group['follower_zones']]
        self.active_faces = ~np.isin(face_zone, follower_zones)
        self.active_vertices = np.unique(self.triangles[self.active_faces])
        reduction = np.full(len(flat), -1, dtype=int)
        reduction[self.active_vertices] = np.arange(len(self.active_vertices))
        self.reduction = reduction
        self.driver_triangles = reduction[self.triangles[self.active_faces]]
        self.followers = np.flatnonzero(reduction < 0)

        rotation_vertices = np.empty((len(self.followers), 3), dtype=int)
        bary = np.empty((len(self.followers), 3), dtype=float)
        claimed = np.zeros(len(self.followers), dtype=bool)
        hosts = []
        for group in groups:
            host = self.triangles[np.isin(face_zone, group['host_zones'])]
            host = host[areas(flat[host]) > 1e-8]
            if not len(host):
                raise ValueError('A shared hanging sheet has no positive-area driver faces')
            hosts.append(host)
            follower_vertices = self.triangles[np.isin(face_zone, group['follower_zones'])]
            eligible = np.isin(self.followers, follower_vertices) & ~claimed
            if eligible.any():
                _, face, bary[eligible] = closest_surface(flat[self.followers[eligible]], flat[host])
                rotation_vertices[eligible] = reduction[host[face]]
                claimed[eligible] = True
        if not claimed.all():
            raise ValueError('A follower vertex has no shared hanging sheet')
        host = np.concatenate(hosts)
        self.host_triangles = reduction[host]
        self.rotation_vertices = rotation_vertices
        self.rotation_weights = bary.copy()
        addresses = rotation_vertices.copy()

        # A truly coincident authored seam is attached exactly to the retained
        # vertex. Nearby linings keep independent UV vertices and an offset.
        distances, ids = cKDTree(flat[self.active_vertices]).query(flat[self.followers])
        coincidence = distances <= 1e-5
        score = np.linalg.norm(mesh['position'][self.followers] - mesh['position'][self.active_vertices[ids]], axis=1)
        coincidence &= score <= .08
        addresses[coincidence] = ids[coincidence, None]
        bary[coincidence] = (1., 0., 0.)
        self.coincident_followers = int(coincidence.sum())

        active_ids = np.arange(len(self.active_vertices))
        self.map = sparse.csr_matrix(
            (np.r_[np.ones(len(active_ids)), bary.ravel()],
             (np.r_[self.active_vertices, np.repeat(self.followers, 3)], np.r_[active_ids, addresses.ravel()])),
            shape=(len(flat), len(active_ids)))
        self.map.eliminate_zeros()
        reference = mesh['position'] if neutral_gap else flat
        self.reference_offsets = reference[self.followers] - (self.map @ reference[self.active_vertices])[self.followers]
        host_reference = reference[host]
        self.rest_frames = triangle_frames(host_reference)
        self.frame_weights = areas(host_reference)

    def offsets(self, driver):
        result = np.zeros((self.map.shape[0], 3))
        if not len(self.followers):
            return result
        current_frames = triangle_frames(driver[self.host_triangles])
        frames = current_frames @ self.rest_frames.transpose((0, 2, 1))
        average = np.zeros((len(driver), 3, 3))
        for corner in self.host_triangles.T:
            np.add.at(average, corner, frames*self.frame_weights[:, None, None])
        samples = polar(np.einsum('ni,nijk->njk', self.rotation_weights, average[self.rotation_vertices]))
        result[self.followers] = np.einsum('nij,nj->ni', samples, self.reference_offsets)
        return result

    def emit(self, driver):
        return self.map @ driver + self.offsets(driver)

    def mapped_contacts(self, contacts, driver):
        operator = sparse.vstack([c[0] for c in contacts], format='csr')
        direction = np.vstack([c[1] for c in contacts])
        minimum = np.concatenate([c[2] for c in contacts])
        minimum -= np.einsum('ij,ij->i', operator @ self.offsets(driver), direction)
        mapped = (operator @ self.map).tocsr()
        mapped.eliminate_zeros()
        # Identical addresses can only carry their original gap. There is no
        # independent motion to apply to these rows in the shared solve.
        live = np.asarray(abs(mapped).sum(axis=1)).ravel() > 1e-8
        return mapped[live], direction[live], minimum[live]

    def mapped_contours(self, contour, driver):
        if contour is None:
            return None
        operator, goal = contour
        return operator @ self.map, goal - operator @ self.offsets(driver)


def redirect_carriers(zones, replacements, native):
    """Project removed supports onto surviving sheets without creating a dependency loop."""
    # Install fixed links first. Each redirect then sees every retained dependency
    # and all earlier redirects, including links through other sheets.
    parents = {z['id']: z['carrier']['zone'] for z in zones
               if z.get('carrier') and z['carrier']['zone'] not in replacements}

    def available(child, host):
        seen = {child}
        while host not in seen:
            if host not in parents:
                return True
            seen.add(host)
            host = parents[host]
        return False

    for zone in zones:
        carrier = zone.get('carrier')
        if not carrier or carrier['zone'] not in replacements:
            continue
        child = zone['id']
        choices = [host for host in replacements[carrier['zone']]
                   if host not in replacements and available(child, host)]
        if not choices:
            raise ValueError(f'No independent shared drape carrier for zone {child}')
        if len(choices) > 1:
            support = np.asarray(zone['support']['points'])
            if not len(support):
                support = native[zone['sourceFaces']].mean(axis=1)
            host = min(choices, key=lambda h: np.median(closest_surface(
                support, native[zones[h]['sourceFaces']])[0]))
        else:
            host = choices[0]
        parents[child] = carrier['zone'] = host


def compile_driver(pair, mesh, analysis, source, groups):
    _, full_graph, _ = compile_constraints(source, analysis, mesh)
    driver = {'position': mesh['position'][pair.active_vertices], 'triangles': pair.driver_triangles}
    graph = dict(full_graph, faceZone=full_graph['faceZone'][pair.active_faces],
                 roots={key: pair.reduction[roots[pair.reduction[roots] >= 0]]
                        for key, roots in full_graph['roots'].items()})
    reduced = deepcopy(analysis)
    replacements = {follower: group['host_zones'] for group in groups for follower in group['follower_zones']}
    native = mesh['sourcePosition']
    redirect_carriers(reduced['zones'], replacements, native)
    pending, ordered = list(graph['order']), []
    while pending:
        ready = [z for z in pending if not reduced['zones'][z].get('carrier') or
                 reduced['zones'][z]['carrier']['zone'] in ordered]
        if not ready:
            raise ValueError('Shared drape carrier relationships became cyclic')
        ordered.extend(ready)
        pending = [z for z in pending if z not in ready]
    graph['order'] = ordered
    return driver, graph, reduced


def oriented_faces(position, triangles, reference_normal):
    return np.flatnonzero(np.einsum('ij,ij->i', reference_normal, face_cross(position, triangles)) <= 0.)


def corrections(pair, driver, position, reference, rest, weld, samples, body, body_normals,
                source_normals, held):
    triangles = pair.triangles
    if samples.shape[0]:
        _, _, _, hit, direction, gap = surface(samples @ position, body, body_normals)
        gap += samples.allowed_depth
        hit -= samples.allowed_depth[:,None]*direction
        held['body'] |= gap < .45
        use = held['body']
        body_rows = (samples[use], direction[use], np.einsum('ij,ij->i', hit[use], direction[use])+.14)
    else:
        gap = np.empty(0)
        body_rows = (samples, np.empty((0, 3)), gap)
    changed = np.flatnonzero((np.linalg.norm(position-reference, axis=1)[triangles] > .015).any(axis=1))
    layer = new_layer_pairs(position, triangles, weld, reference, rest, changed)
    orientation = oriented_faces(position, triangles, source_normals)
    held['layers'] = np.unique(np.vstack((held['layers'], layer)), axis=0)
    held['orientation'] = np.union1d(held['orientation'], orientation)
    stats = dict(body_overlap=int((gap < -.1).sum()), layer_crossings=len(layer), orientation_flags=len(orientation))
    if not any(stats.values()):
        return stats, None
    rows = (body_rows, layer_contacts(held['layers'], triangles, reference, rest, axes=held['axes']),
            orientation_contacts(held['orientation'], position, source_normals, triangles))
    return stats, pair.mapped_contacts(rows, driver)


class DivergentContact(RuntimeError):
    """The shared driver has folded a substantial part of its source."""


def diverging(rounds, face_count):
    latest = rounds[-1]
    if latest['orientation_flags'] <= .01 * face_count:
        return False
    return len(rounds) == 1 or all(latest[k] > 2 * rounds[-2][k]
                                  for k in ('orientation_flags', 'layer_crossings'))


def contact_pass(pair, initial, reference, rest, weld, samples, body, limit, update):
    driver = initial
    rounds = []
    body_normals = normals(body)
    source_normals = normals(rest[pair.triangles])
    held = dict(axes={}, body=np.zeros(samples.shape[0], dtype=bool), layers=np.empty((0, 2), dtype=int),
                orientation=np.empty(0, dtype=int))
    for _ in range(limit):
        stats, rows = corrections(pair, driver, pair.emit(driver), reference, rest, weld, samples,
                                  body, body_normals, source_normals, held)
        rounds.append(stats)
        print('Shared panel contact', stats, flush=True)
        if diverging(rounds, len(pair.triangles)):
            raise DivergentContact(str(stats))
        if rows is None or not rows[0].shape[0]:
            break
        driver = update(driver, rows)
    return driver, rounds


def fade(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def source_rim(points, faces):
    # Weld duplicate source addresses so split UVs do not create free edges.
    _, representative, welded = np.unique(points.round(4), axis=0, return_index=True, return_inverse=True)
    edges = np.sort(welded[faces[:, [[0,1],[1,2],[2,0]]]].reshape(-1,2), axis=1)
    edge, count = np.unique(edges, axis=0, return_counts=True)
    return representative[edge[(count == 1) & (edge[:,0] != edge[:,1])]]


def fair_rim(rest, seed, faces, domain, held):
    rim = source_rim(rest, faces)
    vertices, eq = np.unique(rim, return_inverse=True)
    a, b = eq.reshape(-1,2).T
    length = np.maximum(np.linalg.norm(rest[rim[:,1]]-rest[rim[:,0]],axis=1), .2)
    weight = 17.**2/(length*length)
    total = np.bincount(np.r_[a,b],np.tile(weight,2),minlength=len(vertices))
    helm = sparse.diags(1.+total)-sparse.csr_matrix((np.tile(weight,2),(np.r_[a,b],np.r_[b,a])),shape=(len(vertices),)*2)
    delta = seed[vertices]-rest[vertices]
    fixed = held[vertices]
    free = ~fixed
    residual = delta.copy()
    residual[free] = sparse.linalg.spsolve(helm[free][:,free].tocsc(),delta[free]-helm[free][:,fixed]@delta[fixed])
    correction = residual-delta
    # Transfer the free-edge residual into its immediate neighborhood while
    # holding actual attachment addresses fixed.
    distance, nearest = cKDTree(rest[vertices]).query(rest[domain])
    adjusted = seed.copy()
    adjusted[domain] += correction[nearest]*(1.-fade(distance/22.))[:,None]
    adjusted[held] = seed[held]
    return adjusted, rim, vertices


def keep_driver_stencil(mask, pair):
    """Keep the positional and rotation stencils of protected follower vertices."""
    selected = mask[pair.followers]
    retained = mask[pair.active_vertices].copy()
    ids = np.unique(pair.rotation_vertices[selected])
    retained[ids] = True
    supported_faces = np.isin(pair.host_triangles,ids).any(axis=1)
    retained[pair.host_triangles[supported_faces]] = True
    retained[np.unique(pair.map[pair.followers[selected]].indices)] = True
    return retained


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    w = np.cumsum(weights[order])
    return float(np.interp(q*w[-1],w,values[order]))


def infer_transition(points, faces, source_body, support_y):
    """Walk the steady body-clearance trend down from the analyzed suppo"""
    cells = points[faces]
    centers = cells.mean(axis=1)
    clearance = source_body.gap(centers)
    area = areas(cells)
    y = centers[:,1]
    step = 10.
    high = np.floor(y.max()/step)*step
    low = np.floor(y.min()/step)*step
    profile = []
    for top in np.arange(high+step,low,-step):
        use = (y > top-step)&(y <= top)
        if use.sum() >= 3:
            profile.append((float(top-step/2),weighted_quantile(clearance[use],area[use],.25)))
    if not profile:
        return None
    h, g = np.asarray(profile).T
    g = median_filter(g,size=3,mode='nearest')
    locks_through = h >= np.median(support_y)
    if locks_through.any() and np.count_nonzero(~locks_through) > 2:
        start = max(0,int(np.flatnonzero(locks_through)[-1]))
        # Permit a thin near-body extension below the analyzed support
        # contour. Reject isolated distant touches once the panel is loose.
        while start and g[start] > 12.:
            start -= 1
    else:
        start = 0
    fitted_index = start
    while fitted_index+1 < len(h) and g[fitted_index+1] <= 12.:
        fitted_index += 1
    loose_index = next((i for i in range(fitted_index+1,len(h)-1) if np.all(g[i:i+2]>=23.)),len(h)-1)
    fixed, loose = float(h[fitted_index]-step/2),float(h[loose_index]+step/2)
    if fixed-loose<40.:
        loose = fixed-40.
    return fixed,loose,[[float(y),float(d)] for y,d in zip(h,g)]


def crossing_folds(rest, baseline, candidate, triangles, weld, zones=None):
    """Identify folds introduced by the handoff, ignoring rotations without contact."""
    from v4_ring_contact import strict_crossing
    before = face_cross(baseline, triangles)
    after = face_cross(candidate, triangles)
    flipped = np.flatnonzero(np.einsum('ij,ij->i', before, after) < 0.)
    if not len(flipped):
        return False
    pairs = new_layer_pairs(candidate, triangles, weld, baseline, rest, flipped)
    if not len(pairs):
        return False
    # The overlay pairs lining and trim later. Test a fold against
    # its own sheet, where the overlay cannot restore layer order.
    if zones is not None:
        pairs = pairs[zones[pairs[:, 0]] == zones[pairs[:, 1]]]
        if not len(pairs):
            return False
    # A vanilla-only exemption can leave earlier fit contacts in this list.
    a, b = triangles[pairs].transpose(1, 0, 2)
    return bool((~strict_crossing(baseline[a], baseline[b])).any())


def carry_independent(mesh, zones, analysis, hanging, assembly, baseline, proposed, source_body, protected):
    # A separate hanging sheet may share the waist with a fitted layer.
    # Carry the fitted displacement into its free length in source space.
    t, rest = mesh['triangles'], mesh['position']
    by_id = {z['id']:z for z in analysis['zones']}
    sheets = {by_id[i]['sheet'] for i in hanging - assembly if not by_id[i].get('carrier')}
    if not sheets:
        return
    liners = [i for i,z in by_id.items() if z.get('effectiveModel',z['model'])=='body-relative']
    if not liners:
        return
    inner = np.unique(t[np.isin(zones,liners)])
    if not len(inner):
        return
    tree = cKDTree(rest[inner])
    for sheet in sorted(sheets):
        ids = {i for i in hanging if by_id[i]['sheet']==sheet}
        faces = t[np.isin(zones, sorted(ids))]
        vertices = np.unique(faces)
        points = np.asarray([p for i in sorted(ids) for p in by_id[i].get('support',{}).get('points',[])])
        if not len(vertices) or not (tree.query(rest[vertices])[0] < 12.).any():
            continue
        if len(points)<3 or len(faces)<3 or np.ptp(rest[vertices,1]) < 40.:
            continue
        # Sparse decorations may have no measurable row of clearance.
        transition = infer_transition(mesh['flatPosition'],faces,source_body,points[:,1])
        if transition is None:
            continue
        top,bottom,_ = transition
        y = rest[vertices,1]
        band = vertices[(y<=top)&(y>=top-40.)]
        if len(band)<6 or not (y<bottom).any():
            continue
        expanded=set(ids)
        while True:
            children={i for i,z in by_id.items() if z.get('carrier',{}).get('zone') in expanded}
            if children<=expanded:
                break
            expanded.update(children)
        moving=np.unique(t[np.isin(zones,sorted(expanded-assembly))])
        # Preserve fixed and shared boundaries. Detached trim keeps its
        # prefit offset until the normal attachment transfer.
        fixed=np.unique(t[~np.isin(zones,sorted(expanded-assembly))])
        moving=np.setdiff1d(moving[~protected[moving]],fixed)
        if not len(moving):
            continue
        xz=rest[:,[0,2]]
        dist,j=cKDTree(xz[band]).query(xz[moving], k=min(36,len(band)))
        w=np.exp(-.5*(dist/32.)**2)
        shift=baseline[band]-rest[band]
        carry=(w[:,:,None]*shift[j]).sum(axis=1)/np.maximum(w.sum(axis=1)[:,None],1.e-12)
        a=fade((top-rest[moving,1])/(top-bottom))
        proposed[moving]=baseline[moving]+a[:,None]*(rest[moving]+carry-baseline[moving])



def solve_handoff(**context):
    pair = context['pair']
    mesh = context['mesh']
    case = context['driver_mesh']
    graph = context['graph']
    garment = context['analysis']
    analysis = context['driver_analysis']
    groups = context['groups']
    zones = context['labels']
    fitted = context['fitted']
    triangles = mesh['triangles']
    rest = mesh['position']
    baseline = pair.emit(fitted)
    source_body = context['source_body']
    target_body = context['target_body']
    cloth = context['cloth']
    weld = context['weld']
    raw, _, protected, report = route_compiled(case,fitted,analysis,graph,blend_layers=False)
    ordinary = coherent_motion(case,fitted,raw,protected)
    raw_full = pair.emit(raw)
    proposed_full = pair.emit(ordinary)
    hanging = set(report['hangingZones'])
    candidates = [(i,g) for i,g in enumerate(groups) if set(g['host_zones'])&hanging]
    if len(candidates)!=1:
        raise ValueError('A shared handoff requires one analyzed hanging assembly')
    index, group=candidates[0]
    host = set(group['host_zones'])
    assembly_zones = host|set(group['follower_zones'])
    while True:
        child={x['id'] for x in analysis['zones'] if x.get('carrier',{}).get('zone') in assembly_zones}
        if child <= assembly_zones:
            break
        assembly_zones |= child
    locked = np.ones(len(rest),bool)
    locked[pair.active_vertices] = protected
    carry_independent(mesh,zones,garment,hanging,assembly_zones,baseline,proposed_full,source_body,locked)
    expanded = list(groups)
    expanded[index] = {**group,'follower_zones':sorted(assembly_zones-host)}
    shared=SharedPanel(mesh,zones,True,expanded)
    outer=shared.active_vertices
    driver_rest=rest[outer]
    driver_faces=np.isin(zones[shared.active_faces],sorted(host))
    host_vertices=np.unique(shared.driver_triangles[driver_faces])
    host_move=np.isin(np.arange(len(outer)),host_vertices)
    host_faces=np.isin(zones,sorted(host))
    assembly=np.isin(zones,sorted(assembly_zones))
    skin=np.isin(zones,[x['id'] for x in garment['zones'] if x.get('effectiveModel',x['model'])=='skin'])
    body_relative=np.isin(zones,[x['id'] for x in garment['zones']
                                if x.get('effectiveModel',x['model']) in ('skin','body-relative')])
    support=np.concatenate([np.asarray(analysis['zones'][z]['support']['points']) for z in sorted(host)])
    transition=infer_transition(mesh["flatPosition"],triangles[host_faces],source_body,support[:,1])
    if transition is None:
        raise ValueError("No sampled clearance rows for the hanging sheet")
    top,bottom,_=transition
    print('Automatic source handoff', top, bottom, flush=True)
    at_waist = np.zeros(len(rest),bool)
    at_waist[triangles[assembly&(rest[triangles,1].max(axis=1)>=top)]]=True
    at_waist[triangles[body_relative]]=True
    # Waist constraints on decorative followers must not lock the parent
    # through the wider rotation stencil. Preserve shared roots and seams.
    groups_found = garment.get('detectedAssemblies', []) + garment.get('nestedAssemblies', [])
    accessories = {i for g in groups_found for i in g['members']} & assembly_zones
    host_mask = at_waist.copy()
    if accessories:
        aux = np.isin(zones, sorted(accessories))
        only = np.setdiff1d(np.unique(triangles[aux]), np.unique(triangles[~aux]))
        host_mask[np.intersect1d(only, shared.followers)] = False
    held=keep_driver_stencil(host_mask,shared)
    original_address=pair.reduction[outer]
    held|=protected[original_address]
    for z in host:
        roots=pair.active_vertices[graph['roots'][z]]
        addresses=shared.reduction[roots]
        held[addresses[addresses>=0]]=True
    seam_op=positional_pairs(driver_rest,mesh['flatPosition'][outer])
    joined=seam_op.indices.reshape(-1,2)
    same=np.linalg.norm(driver_rest[joined[:,0]]-driver_rest[joined[:,1]],axis=1)<1e-5
    side=host_move[joined]
    anchors=joined[same&(side[:,0]!=side[:,1])]
    swap=~host_move[anchors[:,0]]
    anchors[swap]=anchors[swap,::-1]
    held[anchors.ravel()]=True
    start=baseline[outer].copy()
    start[anchors[:,0]]=start[anchors[:,1]]
    weight=fade((top-driver_rest[:,1])/(top-bottom))
    host_enabled=host_move&~held
    proposed=proposed_full[outer].copy()
    proposed[host_move]=start[host_move]
    # Carry the displacement at the last held row down each hanging panel.
    faces = shared.driver_triangles[driver_faces]
    boundary = faces[host_enabled[faces].any(1) & held[faces].any(1)]
    anchors_at_edge = np.unique(boundary[held[boundary]])
    anchors_at_edge = anchors_at_edge[driver_rest[anchors_at_edge,1] >= bottom]
    supported = raw_full[outer].copy()
    if len(anchors_at_edge) >= 3:
        xz = driver_rest[:,[0,2]]
        dist, idx = cKDTree(xz[anchors_at_edge]).query(xz[host_enabled], k=min(12,len(anchors_at_edge)))
        kernel = np.exp(-0.5*(dist/22.)**2)
        shift = start[anchors_at_edge]-supported[anchors_at_edge]
        carry = (kernel[:,:,None]*shift[idx]).sum(1)/np.maximum(kernel.sum(1)[:,None],1e-12)
        supported[host_enabled] += carry
    proposed[host_enabled]+=weight[host_enabled,None]*(supported[host_enabled]-start[host_enabled])
    proposed[held]=start[held]
    rimmed,_,rim_vertices=fair_rim(driver_rest,proposed,shared.driver_triangles[driver_faces],host_vertices,held)
    proposed[host_enabled]+=weight[host_enabled,None]*(rimmed[host_enabled]-proposed[host_enabled])
    # Keep separate render vertices on a coincident source seam at their
    # fitted separation by applying one displacement to the whole address.
    # A fixed copy owns the displacement when a seam touches a held region.
    addresses=np.c_[mesh['flatPosition'][outer].round(4),driver_rest.round(3)]
    _,seam_group=np.unique(addresses,axis=0,return_inverse=True)
    order=np.lexsort((np.arange(len(outer)),~held,seam_group))
    first=np.r_[True,np.diff(seam_group[order])!=0]
    owner=order[first][seam_group]
    proposed=start+(proposed-start)[owner]
    # Carry new trim from its old offset at the held waist, transitioning to
    # the source-relative shared binding as it enters the free drape.
    trim_weight=fade((top-rest[:,1])/(top-bottom))
    trim_weight[at_waist]=0.
    residual=baseline-shared.emit(baseline[outer])
    apply=np.zeros(len(rest))
    added=np.setdiff1d(shared.followers,pair.followers)
    apply[added]=1.-trim_weight[added]
    residual*=apply[:,None]

    round_log=[]
    target_normal=normals(target_body)
    native_center=mesh["flatPosition"][triangles[cloth]].mean(axis=1)
    native_gap=source_body.gap(native_center)

    def emit(q):
        emitted=shared.emit(q)+residual
        old=pair.emit(emitted[pair.active_vertices])
        emitted[pair.followers]=old[pair.followers]
        return emitted

    candidate=emit(proposed)
    moved=np.linalg.norm(candidate-baseline,axis=1)
    centers=candidate[triangles[cloth]].mean(axis=1)
    near=signed_samples(centers,target_body)<9.
    inspect=cloth[(near&(native_gap>=-.25))&((moved[triangles[cloth]]>.001).any(axis=1)|assembly[cloth])]
    samples=samples_for(inspect,mesh["flatPosition"],triangles,source_body)
    nearby_skin=np.empty(0,dtype=int)
    if skin.any():
        skin_points=candidate[triangles[skin]].reshape(-1,3)
        face_centers=candidate[triangles].mean(axis=1)
        within=np.all((face_centers>=skin_points.min(axis=0)-35.)&
                      (face_centers<=skin_points.max(axis=0)+35.),axis=1)
        nearby_skin=np.flatnonzero(assembly&within)

    # From the start of the handoff downward, give contact corrections longer
    # support in the hanging direction while preserving the attachment stops.
    field_points=proposed.copy()
    down=np.maximum(top-field_points[host_move,1],0.)
    field_points[host_move,1]+=.55*down
    basis, shape=grid_for(field_points,held,spacing=32.)
    allow=(~held)&(host_move|(np.linalg.norm(proposed-start,axis=1)>.001))
    point_scale=allow.astype(float)
    point_scale[host_move]*=weight[host_move]
    basis=(sparse.diags(point_scale)@basis)[owner]
    retained_body=np.zeros(samples.shape[0],bool)
    retained_skin=np.empty((0,2),int)
    driver=proposed.copy()
    for step in range(5):
        candidate=emit(driver)
        _,_,_,hit,direction,gap=surface(samples@candidate,target_body,target_normal)
        gap += samples.allowed_depth
        hit -= samples.allowed_depth[:,None]*direction
        bad=gap<-.1
        if len(nearby_skin):
            pairs=new_layer_pairs(candidate,triangles,weld,baseline,rest,nearby_skin)
            skin_net=pairs[skin[pairs].any(axis=1)&assembly[pairs].any(axis=1)]
        else:
            skin_net=np.empty((0,2),int)
        round_log.append({'body_clip_probes':int(bad.sum()),'deepest_body_probe_mm':float(-gap[bad].min(initial=0.)),
                          'new_skin_crossings_vs_prefit':len(skin_net)})
        print('Fresh drape clearance', step+1, round_log[-1], flush=True)
        if (not bad.any() and not len(skin_net)) or step==4:
            break
        retained_body|=gap<.45
        retained_skin=np.unique(np.vstack((retained_skin,skin_net)),axis=0)
        body_rows=(samples[retained_body],direction[retained_body],
                   np.einsum('ij,ij->i',hit[retained_body],direction[retained_body])+.14)
        skin_rows=layer_contacts(retained_skin,triangles,baseline,rest)
        discrepancy=candidate-shared.emit(driver)
        def account(rows):
            op,axis,minimum=rows
            return op,axis,minimum-np.einsum('ij,ij->i',op@discrepancy,axis)
        mapped=shared.mapped_contacts([account(body_rows),account(skin_rows)],driver)
        updated=project_field(basis,shape,*mapped,proposed)
        if np.linalg.norm(updated-driver,axis=1).max()<.002:
            break
        driver=updated
    final=emit(driver)
    if crossing_folds(rest, baseline, final, triangles, weld, zones):
        raise ValueError('Waist handoff introduced a crossing fold')
    anchor_gap=np.linalg.norm(final[outer[anchors[:,0]]]-final[outer[anchors[:,1]]],axis=1)
    snaps=np.ones(len(rest),bool)
    snaps[outer[anchors[:,0]]]=False
    waist_points=(at_waist&snaps)
    assembled_mask=np.zeros(len(rest),bool)
    assembled_mask[np.unique(triangles[assembly])]=True
    fixed_waist=waist_points&assembled_mask
    baseline_centers=baseline[triangles[host_faces]].mean(axis=1)
    new_centers=final[triangles[host_faces]].mean(axis=1)
    source_centers=rest[triangles[host_faces]].mean(axis=1)
    area=areas(rest[triangles[host_faces]])
    rear=(source_centers[:,2]<-65.)&(np.abs(source_centers[:,0])>30.)&(np.abs(source_centers[:,0])<140.)
    pattern=[]
    for y in np.arange(np.ceil(bottom/25.)*25.-325.,top+1.,25.):
        near=rear&(np.abs(source_centers[:,1]-y)<=12.5)
        if near.any():
            final_depth=np.average(source_centers[near,2]-new_centers[near,2],weights=area[near])
            base_depth=np.average(source_centers[near,2]-baseline_centers[near,2],weights=area[near])
            pattern.append([float(y),float(base_depth),float(final_depth)])
    report['automaticHandoff']={'preserve_above_source_y_mm':top,'full_drape_below_source_y_mm':bottom,
                                'assembly_zones':sorted(assembly_zones),'exact_handoff_pairs':len(anchors),
                                'max_handoff_gap_mm':float(anchor_gap.max(initial=0.)),
                                'driver_seam_copies_sharing_displacement':int((owner!=np.arange(len(owner))).sum()),
                                'max_held_assembly_vertex_delta_mm':float(np.linalg.norm(final[fixed_waist]-baseline[fixed_waist],axis=1).max(initial=0.)),
                                'free_rim_vertices':len(rim_vertices),'drape_sample_count':samples.shape[0],
                                'rear_profile_source_y_prefit_and_final_posterior_mm':pattern}
    saved_anchor=np.zeros(len(rest),dtype=bool)
    saved_anchor[outer[held]]=True
    saved_anchor[outer[anchors[:,0]]]=False
    if not np.array_equal(final[saved_anchor],baseline[saved_anchor]):
        raise ValueError('Fresh drape changed a fixed position')
    return final, saved_anchor[pair.active_vertices], report, round_log


def fallback_shared(**ctx):
    pair,driver,fitted=ctx['pair'],ctx['driver_mesh'],ctx['fitted']
    mesh=ctx['mesh']
    proposed,_,anchors,report=route_compiled(driver,fitted,ctx['driver_analysis'],ctx['graph'])
    baseline,emitted=pair.emit(fitted),pair.emit(proposed)
    rest,tri=mesh['position'],mesh['triangles']
    cloth=ctx['cloth']
    target=ctx['target_body']
    source=ctx['source_body']
    moving=cloth[(np.linalg.norm(emitted-baseline,axis=1)[tri[cloth]]>1e-8).any(axis=1)]
    if not len(moving):
        return emitted,anchors,report,[]
    native_gap=source.gap(mesh["flatPosition"][tri[cloth]].mean(axis=1))
    fitted_gap=signed_samples(baseline[tri[cloth]].mean(axis=1),target)
    proposed_gap=signed_samples(emitted[tri[moving]].mean(axis=1),target)
    near=np.union1d(cloth[(native_gap>=-.25)&(fitted_gap<1.3)],moving[proposed_gap<3.])
    samples=samples_for(near,mesh["flatPosition"],tri,source)
    basis,shape=grid_for(fitted,anchors)
    def update(_, rows):
        return project_field(basis,shape,*rows,proposed)
    final, rounds=contact_pass(pair,proposed,baseline,rest,ctx['weld'],samples,target,6,update)
    if not np.array_equal(final[anchors],fitted[anchors]):
        raise ValueError('Drape changed protected anchors')
    return pair.emit(final),anchors,report,rounds


def wrap_shared(store):
    def solve(**ctx):
        hanging=set(hanging_zones(ctx['driver_mesh'],ctx['driver_analysis'],ctx['graph'])[0])
        groups=[group for group in ctx['groups'] if set(group['host_zones'])&hanging]
        store['draped_groups']=groups
        if len(groups)==1:
            try:
                result=solve_handoff(**ctx)
                store['automatic_handoff']=result[2].get('automaticHandoff',{})
                return result
            except (ValueError,IndexError) as exc:
                store['automatic_handoff_fallback']=f'{type(exc).__name__}: {exc}'
                print('Automatic handoff fallback:',str(exc),flush=True)
        return fallback_shared(**ctx)
    return solve
