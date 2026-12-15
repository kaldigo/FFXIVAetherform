"""V4 working density from the incoming model and selected fitting surface."""
import json
from pathlib import Path
from functools import partial

import numpy as np

from compare_af_bases import closest_surface
from garment_analysis import analyze, chains, incidence, save_analysis
from garment_pipeline import reconstruct
from garment_topology import weld_garment
from native_lineage import face_domains
from normal_tessellation import refine
from reference_surface import load_snapshot, mesh_arrays
from v4_body_rings import predict
from v4_deformation import contact_surface, PROBE_BARY, arap, local_outward_guide, normals, positional_pairs, surface


SAMPLES = np.vstack((PROBE_BARY, np.eye(3)))


def native_reference(snapshot, materials):
    header, data, meshes = load_snapshot(snapshot)
    bones = header['tables']['Bones']
    names = [Path(row['path']).name for row in materials]
    fields = {key: [] for key in ('sourcePosition', 'sourceNormal', 'sourceUv', 'sourceWeights',
                                  'sourceGroups', 'sourceMesh', 'sourceMaterial')}
    for mesh in meshes:
        material = names.index(Path(mesh['material']).name)
        position, normal, uv, weights = mesh_arrays(header, data, mesh, bones)
        for key, value in zip(fields, (position, normal, uv, weights, [f'material_{material}']*len(position),
                                       [mesh['id']]*len(position), [material]*len(position))):
            fields[key].extend(value)
    result = {key: np.asarray(value) for key, value in fields.items()}
    result.update(face_domains(header, meshes), boneNames=np.asarray(bones), sourceModelHash=np.asarray(header['sha256']))
    result["sharedReverseFaces"] = np.array(True)
    return result


def edge_limits(triangles,corner_normals,base_edge,factor,skin,feature,
                texture_curvature=None,shape_error_mm=.5,flat_span_mm=40.,rim_curvature=None):
    edge=triangles[:,[1,2,0]]-triangles[:,[0,1,2]];length=np.maximum(np.linalg.norm(edge,axis=2),1e-9)
    angle=np.arccos(np.clip(np.sum(corner_normals[:,[0,1,2]]*corner_normals[:,[1,2,0]],axis=2),-1,1));curvature=np.max(angle/length,axis=1)
    if texture_curvature is not None:curvature=np.maximum(curvature,.5*np.asarray(texture_curvature))
    if rim_curvature is not None:curvature=np.maximum(curvature,np.asarray(rim_curvature))
    # A chord-error sampling heuristic. It is not a certified final-fit bound.
    limit=np.minimum(flat_span_mm,np.sqrt(8*shape_error_mm/factor/np.maximum(curvature,1e-12)));limit=np.maximum(limit,1.)
    limit[skin|feature]=np.minimum(limit[skin|feature],base_edge)
    return limit,curvature


def boundary_curvatures(position,inc,face_count):
    boundary=[edge for edge,faces in inc.items() if len(faces)==1];vertex=np.zeros(len(position));result=np.zeros(face_count)
    for nodes,closed in chains(boundary):
        for k in (range(len(nodes)) if closed else range(1,len(nodes)-1)):
            a=position[nodes[k]]-position[nodes[k-1]];b=position[nodes[(k+1)%len(nodes)]]-position[nodes[k]];la=np.linalg.norm(a);lb=np.linalg.norm(b)
            if min(la,lb)<1e-9:continue
            angle=np.arccos(np.clip(a@b/la/lb,-1,1))
            # Sharp authored corners stay corners. Smooth outline turns need
            # samples even when the plate's surface normals are all identical.
            if angle<np.radians(60):vertex[nodes[k]]=max(vertex[nodes[k]],angle/(.5*(la+lb)))
    for edge in boundary:np.maximum.at(result,inc[edge],max(vertex[list(edge)]))
    return result


def gradual_edge_limits(limits, incidence_by_edge):
    """Keep neighboring native faces within one subdivision level of each other."""
    neighbors = np.asarray([faces for faces in incidence_by_edge.values() if len(faces) == 2], dtype=int)
    result = limits.copy()
    while len(neighbors):
        a, b = neighbors.T
        previous = result.copy()
        np.minimum.at(result, a, 2.*previous[b])
        np.minimum.at(result, b, 2.*previous[a])
        if np.array_equal(previous, result):
            break
    return result


def face_probes(position, triangles, barycentric):
    return np.einsum('si,fij->fsj', barycentric, position[triangles]).reshape(-1, 3)


def body_guide(vertices, guide, source_body, target_body):
    x, y, z = vertices.T
    near_chest = (abs(x) < 157.) & (y > 1120.) & (y < 1350.) & (z > 20.)
    return local_outward_guide(vertices, guide, source_body, target_body)[0] if near_chest.any() else guide


def initial_mesh(reference, labels, source_body, near_body_edge, waist=None):
    # Evaluate density on the original shading sheets. An interior edge
    # with two render sides must not count as a four-way garment join.
    vertices, triangles = weld_garment(dict(reference, sharedReverseFaces=False))
    face_incidence = incidence(triangles)
    body_relative = np.isin(labels, ('body-relative', 'articulated-shell'))
    skin = labels == 'skin'
    rim = boundary_curvatures(vertices, face_incidence, len(triangles))
    limits, _ = edge_limits(vertices[triangles], reference['sourceNormal'], 12., 1., skin,
                            np.zeros(len(labels), dtype=bool), rim_curvature=rim)

    # The face distance is the closest of its corners and four interior probes.
    # Blend from the selected close-body sampling to 32 mm at a clear standoff.
    if body_relative.any():
        probes = face_probes(vertices, triangles[body_relative], SAMPLES)
        distance, _, _ = closest_surface(probes, source_body)
        clearance = distance.reshape(-1, len(SAMPLES)).min(axis=1)
        blend = np.clip((clearance - 3.) / 27., 0., 1.)
        limits[body_relative] = near_body_edge + (32. - near_body_edge)*blend**2*(3. - 2.*blend)

    # Keep a shared sampling rate along material joins and across a change of role.
    for faces in face_incidence.values():
        if len(faces) > 2 or (len(faces) == 2 and labels[faces[0]] != labels[faces[1]]):
            limits[faces] = np.minimum(limits[faces], 12.)
    limits = gradual_edge_limits(limits, face_incidence)
    vertices, triangles = weld_garment(reference)
    # Plan the subdivision from the actual draw and morph domains. Shape
    # keys address index occurrences, not unique vertices. Preserve the
    # stock triangulation, refining less only where a draw is under pressure.
    parent=np.arange(len(triangles))
    bary=None
    locked=None
    if waist is not None:
        from waist_interface import split_control
        split = waist.initialize(vertices, triangles)
        if split.pins:
            vertices,triangles,parent,bary=split_control(split,vertices,triangles)
            locked=waist.segments
    scale=np.ones(len(limits))
    mesh=reference['sourceMesh']
    shaped=reference['sourceShapeFace']>=0
    for iteration in range(4):
        p,t,i,b=refine(vertices,triangles,(limits*scale)[parent],shared_faces=True,locked_edges=locked)
        faces=parent[i]
        if iteration==3:break
        changed=False
        for mid in np.unique(mesh):
            native=mesh==mid
            if skin[native].all():continue
            draw=native[faces]
            morph=draw & shaped[faces]
            # Leave space for render splits, morph copies and local contact refinement.
            # Opposite render sheets share position IDs but split in the
            # encoded stream. Count both sides before choosing edge length.
            vertices_needed = max(len(np.unique(t[draw])), draw.sum()/2)
            copies = max(len(np.unique(t[morph])), morph.sum()/2)
            pressure = max(morph.sum()/19000., (vertices_needed+copies)/46500.)
            if pressure<=1:continue
            changed=True
            scale[native]*=max(1.08,np.sqrt(pressure)*1.06)
        if not changed:break
    return (p,t,faces,b if bary is None else b @ bary[i]),scale


def check_ring_clearance(control, labels, source_body, target_body, rings, refinement_edge, waist, vanilla, contact_body=None):
    vertices, triangles, parent, _ = control
    guide, _ = predict(vertices, rings, 60., 'lateral')
    guide = body_guide(vertices, guide, source_body, target_body)
    first_fit = arap(vertices, triangles, guide, positional_pairs(vertices, vertices), pins=waist.driver() if waist else None)[0]
    cloth = np.flatnonzero(labels[parent] != 'skin')
    first = face_probes(vertices, triangles[cloth], SAMPLES)
    moved = face_probes(first_fit, triangles[cloth], SAMPLES)
    source_signed = vanilla.classify(first, record=True)[0]
    collision = target_body if contact_body is None else contact_body
    target_distance, _, _, _, _, target_signed = surface(moved, collision, normals(collision))
    eligible = source_signed >= -.1
    new_clipping = eligible & (target_signed < -.1)
    body_relative = np.isin(labels[parent[cloth]], ('body-relative', 'articulated-shell'))
    near_limit = np.where(body_relative, 5., 2.)
    near = eligible & (target_distance < np.repeat(near_limit, len(SAMPLES)))
    needs_resolution = (near | new_clipping).reshape(-1, len(SAMPLES)).any(axis=1)
    edges = vertices[triangles[cloth]]
    longest = np.linalg.norm(edges - edges[:, [1, 2, 0]], axis=2).max(axis=1)
    body_selected = cloth[needs_resolution & (longest > refinement_edge)]
    report = dict(cloth_probes=len(eligible), source_clearance_eligible=int(eligible.sum()),
                  newly_clipping_probes=int(new_clipping.sum()),
                  deepest_new_probe_mm=float(-target_signed[new_clipping].min(initial=0.)),
                  body_clearance_faces_selected=len(body_selected))
    report.update(working_faces_selected=len(body_selected),
                  distinct_native_faces=len(np.unique(parent[body_selected])))
    return body_selected, report


def local_refinement(control, selected, refinement_edge, waist=None):
    position, triangles, source_faces, source_barycentric = control
    if not len(selected):
        return control
    edges = np.full(len(triangles), np.inf)
    edges[selected] = refinement_edge
    refined_points, refined_triangles, parent, barycentric = refine(position, triangles, edges, shared_faces=True, locked_edges=waist.segments if waist else None)
    return (refined_points, refined_triangles, source_faces[parent],
            barycentric @ source_barycentric[parent])


def build_control(reference, zones, atlas, rings, waist=None):
    """Return the adaptive positions and exact native face and corner addresses."""
    if str(reference["sourceModelHash"]) != zones["sourceHash"]:
        raise ValueError("Zone analysis does not belong to the native source")
    labels = np.full(len(reference["sourcePosition"]), "", dtype="U24")
    sheets = np.full(len(labels), -1, dtype=np.int64)
    for zone in zones["zones"]:
        source_faces = np.asarray(zone["sourceFaces"], dtype=np.int64)
        labels[source_faces] = zone.get("effectiveModel", zone["model"])
        sheets[source_faces] = zone["sheet"]
    # Zone recovery excludes zero-area primitives. Keep original native
    # indices for every visible face and reject missing live faces.
    if not labels.all():
        a,b,c=reference['sourcePosition'].transpose(1,0,2)
        inactive=np.linalg.norm(np.cross(b-a,c-a),axis=1)<=1e-10
        labels[inactive & (labels=='')]='inactive'
    if not len(labels) or not labels.all():
        raise ValueError("Zone analysis must cover the native faces")
    faces = atlas["bodyTriangles"]
    source_body = atlas["mappedPosition"][faces]
    target_body = atlas["targetPosition"][faces]
    reference["reverseSheets"] = sheets
    initial, scale = initial_mesh(reference, labels, atlas["vanilla"].triangles, near_body_edge=10., waist=waist)
    if np.any(labels=='inactive'):
        p,t,parent,bc=initial
        active=labels[parent]!='inactive'
        if not active.any():raise ValueError('No renderable source faces')
        ids=np.unique(t[active])
        if len(ids)!=len(p):raise ValueError('Isolated non-rendering source vertex')
        initial=p,t[active],parent[active],bc[active]
    selected, audit = check_ring_clearance(initial, labels, source_body, target_body, rings, 8., waist, atlas["vanilla"], contact_surface(atlas))
    # The clearance-driven pass can double shape-bearing triangles even
    # when the initial subdivision fits. Replan only those draws, before
    # reconstruction or fitting. Native faces, domains and pins stay intact.
    mesh=reference['sourceMesh']
    shaped=reference['sourceShapeFace']>=0
    max_triangles=(np.iinfo(np.uint16).max+1)//3
    requested=initial[2][selected]
    for attempt in range(5):
        positions, triangles, parents, barycentrics = local_refinement(
            initial, selected, 8.*scale[requested], waist)
        counts=np.bincount(mesh[parents[shaped[parents]]])
        over=np.flatnonzero(counts>max_triangles)
        if not len(over) or attempt==4:
            break
        for mid in over:
            scale[mesh==mid]*=max(1.12,np.sqrt(counts[mid]/max_triangles)*1.08)
    audit['largest_budget_scale']=float(scale.max())
    audit['largest_shape_domain']=int(counts.max(initial=0))
    if not np.allclose(positions[triangles], barycentrics @ reference["sourcePosition"][parents],
                       rtol=0, atol=.001):
        raise ValueError("Adaptively refined mesh has inconsistent native addresses")
    return dict(position=positions, triangles=triangles, sourceFace=parents,
                sourceBarycentric=barycentrics), sheets, audit


def prepare_source(snapshot, assets, zones, atlas, rings, output, *, panels=None, waist=None, strict_reverse=False):
    """Run adaptive tessellation and neutral reconstruction on one runtime source."""
    output = Path(output)
    prepared = output / "prepared"
    prepared.mkdir(parents=True)
    materials = json.loads((Path(assets) / "materials.json").read_text(encoding="utf-8"))
    reference = native_reference(snapshot, materials)
    # Pairing uses only the native geometry and zones. Resolve it before
    # refinement and reuse the same candidates for the driver support check.
    from v4_shared_drape import find_pairs
    drape_pairs = find_pairs(reference["sourcePosition"], zones)
    # Only close linings are ambiguous with reverse copies. Leave ordinary
    # hanging layers with a real offset on their original topology policy.
    if drape_pairs and drape_pairs[0]["p95_attachment_distance_mm"] <= 3.:
        main = drape_pairs[0]
        reference["reverseDriver"] = np.array([main["host_sheet"], main["follower_sheet"],
                                               len(drape_pairs)])
    reference["strictReverse"] = np.array(strict_reverse)
    control, sheets, audit = build_control(reference, zones, atlas, rings, waist)
    panel = None
    if panels is not None:
        from shared_panel import detect
        panel = detect({**reference, **control}, zones)
        if panel is not None:
            panels.append(panel)
    reference_path = prepared / "source-reference.npz"
    control_path = prepared / "control.npz"
    np.savez(reference_path, **reference)
    np.savez(control_path, **control)
    features = analyze(reference, control, materials)
    if waist is not None and len(waist.ids):
        waist.check(control["triangles"])
        features["waistPins"] = waist.ids.tolist()
        features["reconstructionProtectedVertices"] = np.union1d(
            np.asarray(features["reconstructionProtectedVertices"],int),waist.ids).tolist()
    features["sourceSheets"] = sheets.tolist()
    features["sourceDrapePairs"] = drape_pairs
    analysis_path = output / "analysis.json"
    save_analysis(analysis_path, features, reference_path, control_path)
    from v4_lining_clearance import adjust_lining, build_witnesses
    lining, _ = build_witnesses(control["position"], control["triangles"], control["sourceFace"],
                               reference["sourcePosition"], zones)
    adjust = partial(adjust_lining, cloth_witnesses=lining) if lining is not None else None
    reconstruct(reference_path, control_path, analysis_path, snapshot, assets,
                output / "reconstruction", normal_input="neutral", preserve_source_clearance=True,
                adjust_lining=adjust, panel=panel)
    return audit
