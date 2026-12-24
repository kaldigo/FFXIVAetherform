"""V4 drape driven by supports and shared source-sheet addresses."""
from copy import deepcopy
from itertools import product

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d, gaussian_filter, map_coordinates, median_filter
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
                if mesh.get('ringMatch',False) and mesh.get('commonIds') is not None:
                    ids=mesh['commonIds']
                    owner=np.full(len(flat),len(flat))
                    np.minimum.at(owner,ids[host.ravel()],host.ravel())
                    hit=owner[ids[self.followers]]
                    exact=eligible&(hit<len(flat))
                    rotation_vertices[exact]=reduction[hit[exact],None]
                    bary[exact]=(1.,0.,0.)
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
    """Keep normal contact behaviour unless the driver stalls or folds."""
    args = pair, initial, reference, rest, weld, samples, body, limit, update
    try:
        if len(oriented_faces(pair.emit(initial),pair.triangles,normals(rest[pair.triangles]))) > .01*len(pair.triangles):
            raise DivergentContact('Initial fold')
        return _contact_pass(*args, protected=False)
    except DivergentContact:
        return _contact_pass(*args, protected=True)


def _contact_pass(pair, initial, reference, rest, weld, samples, body, limit, update, *, protected):
    driver = initial
    rounds = []
    body_normals = normals(body)
    source_normals = normals(rest[pair.triangles])
    held = dict(axes={}, body=np.zeros(samples.shape[0], dtype=bool), layers=np.empty((0, 2), dtype=int),
                orientation=np.empty(0, dtype=int))
    from v4_ring_contact import limit_folds
    # Limit motion on the driver. Its follower offsets must still be
    # evaluated together on every proposed step.
    active = pair.active_faces
    def bounded(previous, trial):
        return limit_folds(previous, trial, pair.driver_triangles, source_normals[active], weld[active])
    if protected and len(oriented_faces(pair.emit(initial),pair.triangles,source_normals)) > 24:
        driver = bounded(reference[pair.active_vertices], initial)
    for _ in range(limit):
        stats, rows = corrections(pair, driver, pair.emit(driver), reference, rest, weld, samples,
                                  body, body_normals, source_normals, held)
        rounds.append(stats)
        print('Shared panel contact', stats, flush=True)
        if diverging(rounds, len(pair.triangles)):
            raise DivergentContact(str(stats))
        if rows is None or not rows[0].shape[0]:
            break
        trial = update(driver, rows)
        if protected and len(oriented_faces(pair.emit(trial),pair.triangles,source_normals)) > max(24,stats['orientation_flags']+8):
            trial = bounded(driver, trial)
        # A large linearised contact correction can invert a follower
        # through its carrier. Limit the step on the emitted triangles,
        # never interpolate the follower independently of the driver.
        allowance = max(24, len(pair.triangles)//1000, stats['orientation_flags']+16 if protected else stats['orientation_flags']*2)
        for attempt in range(7):
            inverted = len(oriented_faces(pair.emit(trial),pair.triangles,source_normals))
            if inverted <= allowance:
                break
            trial = .5*(driver+trial)
        else:
            break
        if attempt:
            stats['accepted_step'] = 2.**-attempt
        if not protected and (inverted > .01*len(pair.triangles) or (
                attempt >= 2 and stats['body_overlap'] > .25*rounds[0]['body_overlap']
                and sum(z.get('accepted_step',1.) <= .25 for z in rounds) >= 2)):
            raise DivergentContact('Contact folded the driver or stalled on a small step')
        driver = trial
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



def soften_free_span(mesh, proposed, region, fixed, target):
    """Smooth excess displacement of a loose panel, retaining source pleats."""
    rest = mesh['position']
    active = np.asarray(region, bool).copy()
    active[fixed] = False
    active &= np.linalg.norm(proposed-rest,axis=1)>1.e-5
    ids = np.flatnonzero(active)
    if not len(ids) or np.ptp(rest[ids,1]) < 160. or np.prod(np.ptp(rest,axis=0)/36.+8.) > 2000000:
        return proposed
    # Gate on measured space and keep all changes in the driver before
    # emitting its lining. Taper through the actual support boundary.
    room = signed_samples(proposed[ids], target)
    free = fade((room-6.)/18.)
    if not free.any():
        return proposed
    smooth = coherent_motion(mesh, rest, proposed, np.zeros(len(rest),bool), spacing=36.)
    radial = rest[ids][:,[0,2]]
    radial /= np.maximum(1.,np.linalg.norm(radial,axis=1))[:,None]
    excess = ((proposed[ids]-smooth[ids])[:,[0,2]]*radial).sum(1)
    held = np.flatnonzero(~active)
    if len(held):
        distance = cKDTree(rest[held]).query(rest[ids])[0]
        free *= fade(distance/42.)
    amount = free*np.clip(excess*.6, -3., 4.)*fade(np.abs(excess)/5.)
    if not np.any(amount):
        return proposed
    out = proposed.copy()
    out[np.ix_(ids,[0,2])] -= amount[:,None]*radial
    return out


def unresolved_handoff(rounds, faces):
    """A large plateau indicates constrained cloth rather than a free span."""
    if len(rounds) < 3:
        return False
    final = rounds[-1]['body_overlap']
    return (final > max(1., faces*.001, rounds[0]['body_overlap']*.01)
            and final >= .9*rounds[-3]['body_overlap'])


def preserve_upper_fit(source, fitted, draped, report):
    """Keep a long supported sheet from pulling its sleeves into the skirt."""
    if (report.get('drape') or {}).get('upperRestored'):
        report['restoredUpper'] = True
        return draped
    rest = source['position']
    height = rest[:, 1]
    span = np.ptp(height)
    if span < 800. or not report.get('drape'):
        return draped
    h = (height-height.min())/span
    shift = np.linalg.norm(draped-fitted, axis=1)
    if not np.any((h > .7) & (shift > 70.)):
        return draped
    tri = source['triangles']
    upper = tri[((h[tri] > .7) & (shift[tri] > 70.)).any(1)]
    n = face_cross(rest, upper)
    if not np.any(((n*face_cross(draped,upper)).sum(1) <= 0.) &
                  ((n*face_cross(fitted,upper)).sum(1) > 0.)):
        return draped
    w = np.clip((h-.35)/.2, 0., 1.)
    proposal = draped+(fitted-draped)*(w*w*(3.-2.*w))[:,None]
    report['restoredUpper'] = True
    return proposal


def flare_source(mesh):
    """Evaluate native garment corners before any fit-space displacement."""
    if 'sourceBarycentric' not in mesh:
        return mesh['flatPosition']
    corners = mesh['sourceBarycentric'] @ mesh['sourcePosition'][mesh['sourceFace']]
    source = mesh['flatPosition'].copy()
    source[mesh['triangles']] = corners
    return source


def preserve_flare(mesh, proposed, fixed, graph, report, source):
    """Correct a reversed vanilla flare on the solved driver before emission.

    Compare the same cloth addresses on continuous rear profiles. Carry
    only the lost radial support into the loose span. The existing bindings
    emit lining and trim, including their signed offsets, from this driver.
    """
    roots = report.get('hangingZones', [])
    if not roots:
        return proposed
    rest, tri = source, mesh['triangles']
    labels = graph['faceZone']
    routed = np.isin(labels, report['routedZones'])
    free = np.zeros(len(rest), bool)
    free[tri[routed]] = True
    free[tri[~routed]] = False
    free[fixed] = False
    if not free.any():
        return proposed
    # Polar support field in mm, down from the waist and around the rear.
    height = np.arange(1060., 529., -5.)
    angles = np.arange(-90., 91., 3.)
    field = np.zeros((len(height), len(angles)))
    waist_pressure = 0.
    # The outer source panel decides support. A hidden layer under a
    # waistband must not push every panel at the same angle outward.
    def exterior():
        faces = tri
        owner = np.full(field.shape,-1,int)
        p = rest[faces]
        use = (p[:,:,1].max(1)>530.) & (p[:,:,1].min(1)<1060.) & (p[:,:,2].min(1)<0.)
        p, faces, zones = p[use], faces[use], labels[use]
        if not len(p) or np.ptp(p[:,:,1]) < 60.:
            return None
        # Source profiles, carrying barycentric addresses onto the proposal.
        # No comparisons across slits, discontinuities or different sheets.
        src = np.full_like(field, np.nan)
        dst = src.copy()
        for j, angle in enumerate(np.deg2rad(angles)):
            cs, sn = np.cos(angle), np.sin(angle)
            x = p[:,:,0]*cs+p[:,:,2]*sn
            f = np.flatnonzero((x.min(1)<=0.) & (x.max(1)>=0.))
            y = p[f,:,1]
            lo = np.searchsorted(-height,-y.max(1))
            count = np.searchsorted(-height,-y.min(1),side="right")-lo
            i = np.arange(count.sum())+np.repeat(lo-count.cumsum()+count,count)
            if not len(i):
                continue
            f = np.repeat(f,count)
            w = np.cross(x[f], p[f,:,1]-height[i,None])
            den = w.sum(1)
            w /= np.where(abs(den)>1.e-8,den,np.nan)[:,None]
            r = (w*(sn*p[f,:,0]-cs*p[f,:,2])).sum(1)
            good = np.flatnonzero((w.min(1)>=-1.e-7)&(r>60.))
            order = good[np.argsort(-r[good])]
            hit = order[np.unique(i[order],return_index=True)[1]]
            q = np.einsum("ij,ijk->ik",w[hit],proposed[faces[f[hit]]])
            owner[i[hit],j] = zones[f[hit]]
            src[i[hit],j] = r[hit]
            dst[i[hit],j] = sn*q[:,0]-cs*q[:,2]

        return src, dst, owner

    visible = exterior()
    if visible is None:
        return proposed
    src, dst, owner = visible
    for root in np.intersect1d(roots,owner):
        # Keep the authored pleats. Only propagate the missing radial
        # displacement below a broad reversal, allowing a gradual release.
        correction = np.zeros_like(field)
        for step in (8,16,24):
            flare = src[step:]-src[:-step]
            turn = dst[:-step]-dst[step:]
            valid = (owner == root) & np.isfinite(src) & np.isfinite(dst)
            jump = (abs(np.diff(src,axis=0))>10.) | (abs(np.diff(dst,axis=0))>12.)
            valid[1:] &= ~jump
            continuous = np.lib.stride_tricks.sliding_window_view(valid,step+1,axis=0).all(-1)
            reversal = continuous & (flare>2.) & (turn>1.5)
            broad = gaussian_filter(reversal.astype(float),(1.,1.5))>.15
            # Mixed bends have their own curvature. Keep some of that
            # turn instead of driving the whole interval to a flat line.
            bends = np.lib.stride_tricks.sliding_window_view(np.diff(src,axis=0)<-.5,step,axis=0).any(-1)
            amount = (turn+1.) * np.where(bends,.95,1.)
            # Near the fitted waistband a short inward section may be
            # intentional. Fade support into that boundary instead of
            # propagating a waistband offset down the entire panel.
            amount *= fade((height[0]-height[:-step])/140.)[:,None]
            demand = np.where(continuous & broad & reversal,amount,0.)
            if demand.any():
                first = np.flatnonzero(demand.any(1))[0]
                # Wider spread is only useful near the anchor. Taper it
                # over the last 20 mm of the upper 110 mm so free folds
                # retain their local support rather than leaking it away.
                depth = first*5.
                waist_pressure = max(waist_pressure, fade(1.-depth/140.) * fade((110.-depth)/20.))
            np.maximum(correction[step:],demand,out=correction[step:])
        if not correction.any():
            continue
        for i in range(1,len(height)):
            correction[i] = np.maximum(correction[i],correction[i-1]-.2)
        np.maximum(field,correction,out=field)
    if not field.any():
        return proposed
    # Share support with adjacent rays before smoothing so a narrow
    # crease does not lose most of its correction to adjacent pleats.
    field = maximum_filter1d(field,5,axis=1)
    # Close to the waistband distribute the correction over more of
    # the sheet, avoiding a short hinge immediately below a fixed trim.
    sigma = (1.7+2.*waist_pressure,1.8+2.*waist_pressure)
    field = gaussian_filter(field.clip(0.,18.),sigma,mode="constant")
    report['flareWaistInfluence'] = float(waist_pressure)
    ids = np.flatnonzero(free)
    x,y,z = rest[ids].T
    angle = np.degrees(np.arctan2(x,-z))
    shift = map_coordinates(field,[(height[0]-y)/5.,(angle+90.)/3.],order=1)
    if not len(shift) or shift.max()<1.:
        return proposed
    if (~free).any():
        distance = cKDTree(rest[~free]).query(rest[ids])[0]
        shift *= fade(distance/25.)
    delta = np.zeros_like(proposed)
    delta[np.ix_(ids,[0,2])] = np.c_[x,z]*(shift/np.maximum(np.hypot(x,z),1.))[:,None]
    changed = np.any(delta[tri] != 0., axis=(1,2))
    faces = tri[changed]
    if not len(faces):
        return proposed
    # One line search for the whole assembly. Never introduce a new
    # orientation reversal or allow welded aliases to separate.
    normals0 = face_cross(mesh['position'], faces)
    positive = (normals0*face_cross(proposed, faces)).sum(1)>0.
    for fraction in (1., .5, .25):
        result = proposed + fraction*delta
        if np.all((normals0*face_cross(result, faces)).sum(1)[positive]>0.):
            report['flareSupportMm'] = float(fraction*shift.max())
            return result
    return proposed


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
    host_faces=np.isin(zones,sorted(host))
    assembly=np.isin(zones,sorted(assembly_zones))
    support=np.concatenate([np.asarray(analysis['zones'][z]['support']['points']) for z in sorted(host)])
    transition=infer_transition(mesh["flatPosition"],triangles[host_faces],source_body,support[:,1])
    if transition is None:
        raise ValueError("No sampled clearance rows for the hanging sheet")
    top,bottom,_=transition
    print('Automatic source handoff', top, bottom, flush=True)
    # Preserve the fitted driver, including independent free layers. Blend
    # the coherent support displacement with one common waist transition.
    region=np.zeros(len(rest),bool)
    region[triangles[assembly]]=True
    active=pair.active_vertices
    mask=region[active]
    strength=np.ones(len(fitted))
    strength[mask]=fade((top-rest[active[mask],1])/(top-bottom))
    anchors=protected.copy()
    anchors|=mask&(strength<=0)
    strength[anchors]=0.
    natural = ordinary
    if context.get('soften', True):
        ordinary=soften_free_span(case,ordinary,mask,anchors,target_body)
    proposed=fitted+strength[:,None]*(ordinary-fitted)
    emitted=pair.emit(proposed)
    moving=cloth[(np.linalg.norm(emitted-baseline,axis=1)[triangles[cloth]]>1e-8).any(axis=1)]
    native=source_body.gap(mesh["flatPosition"][triangles[cloth]].mean(1))
    current=signed_samples(baseline[triangles[cloth]].mean(1),target_body)
    near=np.union1d(cloth[(native>=-.25)&(current<1.3)],moving[signed_samples(emitted[triangles[moving]].mean(1),target_body)<3.])
    samples=samples_for(near,mesh['flatPosition'],triangles,source_body)
    basis,shape=grid_for(fitted,anchors)
    basis=sparse.diags(strength)@basis
    def update(_,rows):
        return project_field(basis,shape,*rows,proposed)
    final,rounds=contact_pass(pair,proposed,baseline,rest,weld,samples,target_body,6,update)
    # Evaluate clearance on the original driver if the smoothed field
    # has stalled. Recompute its samples, including follower bindings.
    if ordinary is not natural and unresolved_handoff(rounds,len(triangles)):
        original = solve_handoff(**dict(context, soften=False))
        original[2]['automaticHandoff']['smoothingRejected'] = 'body contact plateau'
        return original
    natural_final = final
    final = preserve_flare(case, final, anchors, graph, report,
                           flare_source(mesh)[pair.active_vertices])
    result=pair.emit(final)
    if crossing_folds(rest,baseline,result,triangles,weld,zones):
        raise ValueError('Waist handoff introduced a crossing fold')
    if not np.array_equal(final[anchors],fitted[anchors]):
        raise ValueError('Drape changed protected anchors')
    if final is not natural_final:
        report['_flareDelta'] = result - pair.emit(natural_final)
    report['automaticHandoff']={'preserve_above_source_y_mm':top,'full_drape_below_source_y_mm':bottom,
        'assembly_zones':sorted(assembly_zones),'original_driver':True}
    return result,anchors,report,rounds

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
    # A long panel can need its upper part restored. Establish this
    # boundary before measuring the flare, otherwise restoration blends
    # away the driver correction. Transport only its delta to the lining.
    if np.ptp(rest[:, 1]) >= 800.:
        emitted = pair.emit(final)
        upper = preserve_upper_fit(mesh, baseline, emitted, {'drape': report})
        if upper is not emitted:
            report['upperRestored'] = True
            active = pair.active_vertices
            posed = upper[active]
            supported = preserve_flare(driver, posed, anchors, ctx['graph'], report,
                                       flare_source(mesh)[active])
            delta = pair.map @ (supported-posed)
            if supported is not posed:
                report['_flareDelta'] = delta
            return upper + delta, anchors, report, rounds
    natural_final = final
    final = preserve_flare(driver, final, anchors, ctx['graph'], report,
                           flare_source(mesh)[pair.active_vertices])
    result = pair.emit(final)
    if final is not natural_final:
        report['_flareDelta'] = result - pair.emit(natural_final)
    return result,anchors,report,rounds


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
