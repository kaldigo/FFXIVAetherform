"""Initial V4 fit from one analyzed, reconstructed garment."""
import numpy as np

from v4_adaptive_source import body_guide
from v4_body_rings import predict
from v4_deformation import contact_surface, arap, positional_pairs, signed_samples
from v4_shared_drape import SharedPanel, compile_driver, contact_pass, find_pairs, route_compiled, solve_drape_contacts, wrap_shared
from zone_constraints import compile_constraints
from v4_ring_contact import clearance, samples_for
from v4_source_contours import constraints, strip_rails, texture_curves, uv_charts


def fit_base(mesh, analysis, atlas, rings, index_maps=None, zones=None):
    """Fit source construction and clear initial body contacts before draping."""
    source_faces = atlas["bodyTriangles"]
    source = atlas["mappedPosition"][source_faces]
    target = atlas["targetPosition"][source_faces]
    rest, triangles, flat = mesh["position"], mesh["triangles"], mesh["flatPosition"]
    source_material = mesh["sourceMaterial"]
    cloth_materials = [int(key) for key, material in analysis["materialRoles"].items()
                       if material["role"] == "cloth"]
    cloth = np.flatnonzero(np.isin(source_material[mesh["sourceFace"]], cloth_materials))
    seams = positional_pairs(rest, flat)
    weld = np.unique(np.c_[flat, rest].round(4), axis=0, return_inverse=True)[1][triangles]
    prediction, _ = predict(rest, rings, 60., "lateral")
    guide = body_guide(rest, prediction, source, target)
    if zones:
        guide = guide_long_sheets(mesh, zones, rest, guide)
    pins = atlas["waist"].driver() if "waist" in atlas else None
    plain = arap(rest, triangles, guide, seams, pins=pins)[0]

    contour, detected, chart = fit_contours(mesh, cloth_materials, index_maps, plain)
    if detected:
        strips = np.isin(chart[mesh["sourceFace"]], [curve[1] for curve in detected if curve[0] == "trim"])
        candidate = arap(rest, triangles, guide, seams, pins=pins, contour=contour, strip_faces=strips)[0]
    else:
        candidate = plain

    source_gap = atlas["vanilla"].gap(mesh["flatPosition"][triangles[cloth]].mean(axis=1))
    target = contact_surface(atlas)
    target_gap = signed_samples(candidate[triangles[cloth]].mean(axis=1), target)
    sample_faces = cloth[(source_gap >= -.25) & (target_gap < 1.3)]
    # Shoes supply their own foot skin. Below the ankle, avoid pushing
    # both sides of a fitted shoe onto the unrelated bare toe surface.
    # Actual cloth/skin and layer contacts remain active on the whole shoe.
    if atlas.get("slot") == "_sho" and len(atlas.get("contactExtras", ())):
        foot_y = atlas["contactExtras"][:,:,1]
        skin = [int(i) for i,m in analysis["materialRoles"].items() if m["role"] == "skin"]
        native = mesh["sourcePosition"][np.isin(source_material,skin)]
        if len(native) and native[:,:,1].min() < np.median(foot_y):
            sample_faces = sample_faces[rest[triangles[sample_faces],1].max(axis=1) >= foot_y.max()-12.]
    samples = samples_for(sample_faces, mesh["flatPosition"], triangles, atlas["vanilla"])
    fitted, contact = clearance(rest, triangles, guide, candidate, seams, contour, samples, target, weld, pins=pins,
                                protect_folds=atlas.get("slot") == "_sho")
    report = dict(clearance_rounds=contact, trim_curves=sum(curve[0] == "trim" for curve in detected),
                  stitch_curves=sum(curve[0] == "stitch" for curve in detected))
    return fitted, cloth, sample_faces, weld, report


def fit_contours(mesh, cloth_materials, index_maps, plain):
    chart, vertices, boundary = uv_charts(mesh["sourcePosition"], mesh["sourceUv"])
    material = np.where(np.isin(mesh["sourceMaterial"], cloth_materials), mesh["sourceMaterial"], -1)
    maps = index_maps if index_maps is not None else {}
    resolution = np.array(next(iter(maps.values())).shape[:2][::-1]) if maps else np.array([1024, 1024])
    curves = list(strip_rails(mesh["sourcePosition"], mesh["sourceUv"], chart, vertices, boundary,
                             resolution, material))
    if maps:
        curves.extend(texture_curves(mesh["sourceUv"], chart, material, maps))
    contour, detected, _ = constraints(mesh, curves, plain)
    return contour, detected, chart


def supported_bindings(mesh, labels, groups):
    """Recheck the sheet coverage limit on the vertices that actually need a driver.

    Shared vertices already follow the driver. They can hide a distant
    extension in the area samples. Rotating that extension as lining folds
    it, so leave unsupported sheets in the ordinary zone solve.
    """
    from compare_af_bases import closest_surface
    from scipy.spatial import cKDTree

    triangles = mesh["triangles"]
    flat = mesh["flatPosition"]
    followers = [z for group in groups for z in group["follower_zones"]]
    active = np.zeros(len(flat), bool)
    active[triangles[~np.isin(labels, followers)]] = True
    supported = []
    for group in groups:
        ids = np.unique(triangles[np.isin(labels, group["follower_zones"])])
        free = flat[ids[~active[ids]]]
        host = triangles[np.isin(labels, group["host_zones"])]
        if len(free):
            # A near vertex proves coverage. Resolve ambiguous distances
            # against full faces using the same 30 mm limit as find_pairs.
            far = cKDTree(flat[np.unique(host)]).query(free)[0] > 30.
            if far.any():
                distances = closest_surface(free, flat[host])[0]
                # A predominantly coincident backface can conceal an
                # unrelated flap. Use the shared seam tolerance and the
                # original 95% test there. Allow ordinary layered panels
                # their overhang if the driver covers at least 70%.
                coincident = np.median(distances) <= .08
                required = .95 if coincident else .70
                offsets = distances[distances > .08] if coincident else distances
                if len(offsets) and (offsets <= 30.).mean() < required:
                    continue
        supported.append(group)
    return supported


def fit_with_drape(mesh, features, zones, source_model, atlas, rings, index_maps=None):
    """Return the provisional fitted and draped garment before attachment/contact auditing."""
    target = contact_surface(atlas)
    reference = atlas.get("vanilla")
    if hasattr(reference, "bridge_cutouts") and len(getattr(reference, "skin", ())):
        materials = [int(i) for i, m in features["materialRoles"].items() if m["role"] == "cloth"]
        cloth = np.isin(mesh["sourceMaterial"][mesh["sourceFace"]], materials)
        reference.bridge_cutouts(mesh["flatPosition"], mesh["triangles"][cloth])
    groups = features.get("sourceDrapePairs")
    if groups is None:
        groups = find_pairs(mesh["sourcePosition"], zones)
    if groups:
        face_zones = np.full(len(mesh["sourcePosition"]), -1, dtype=int)
        for zone in zones["zones"]:
            face_zones[zone["sourceFaces"]] = zone["id"]
        labels = face_zones[mesh["sourceFace"]]
        groups = supported_bindings(mesh, labels, groups)
    if groups:
        result = fit_shared(mesh, features, zones, source_model, atlas, rings, index_maps, groups, labels)
        rounds = result[2]["clearance_rounds"]
        # A long lever arm on a follower can turn a small driver rotation
        # into a fold. Reconsider that binding only on a stalled solve.
        if (rounds and rounds[-1]["body_overlap"] > .25*rounds[0]["body_overlap"]
                and sum("accepted_step" in step for step in rounds) >= 2):
            supported = [g for g in groups if g["p95_attachment_distance_mm"] <= 10.]
            if len(supported) < len(groups):
                other = fit_with_drape(mesh, dict(features,sourceDrapePairs=supported),
                                       zones, source_model, atlas, rings, index_maps)
                def defects(fit):
                    from v4_deformation import face_cross
                    from v4_ring_contact import new_layer_pairs
                    tri = mesh["triangles"]
                    rest = mesh["position"]
                    weld = np.unique(np.c_[mesh["flatPosition"],rest].round(4),
                                     axis=0,return_inverse=True)[1].ravel()[tri]
                    flips = (face_cross(rest,tri)*face_cross(fit,tri)).sum(1)<=0
                    return len(new_layer_pairs(fit,tri,weld,rest,rest,np.arange(len(tri)))), int(flips.sum())
                before, after = defects(result[0]), defects(other[0])
                if after[0] < before[0] and after[1] <= before[1]:
                    other[2]["rejected_long_offset_bindings"] = len(groups)-len(supported)
                    return other
        return result

    fitted, cloth, sample_faces, weld, report = fit_base(mesh, features, atlas, rings, index_maps, zones)
    _, graph, _ = compile_constraints(source_model, zones, mesh)
    proposed, moving_faces, anchors, drape_report = route_compiled(mesh, fitted, zones, graph)
    if "waist" in atlas:
        pins = atlas["waist"].ids
        anchors = np.array(anchors,copy=True)
        if anchors.dtype == bool:
            anchors[pins] = True
        else:
            anchors = np.union1d(anchors,pins)
        proposed[pins] = fitted[pins]
    final = fitted
    drape_rounds = []
    if moving_faces.any():
        rest, triangles = mesh["position"], mesh["triangles"]
        moving = np.intersect1d(np.flatnonzero(moving_faces), cloth)
        if drape_report.get('hangingZones') and len(moving):
            from v4_shared_drape import soften_free_span, preserve_flare, flare_source
            region = np.zeros(len(rest),bool)
            region[triangles[moving]] = True
            proposed = soften_free_span(mesh,proposed,region,anchors,target)
        nearby = moving[signed_samples(proposed[triangles[moving]].mean(axis=1), target) < 3.]
        drape_samples = samples_for(np.union1d(sample_faces, nearby), mesh["flatPosition"], triangles, atlas["vanilla"])
        final = solve_drape_contacts(fitted, proposed, anchors, triangles, weld, rest, drape_samples,
                                     target, drape_rounds) if drape_samples.shape[0] else proposed
        if drape_report.get('hangingZones') and len(moving):
            final = preserve_flare(mesh, final, anchors, graph, drape_report, flare_source(mesh))
    if not np.isfinite(final).all() or not np.array_equal(final[anchors], fitted[anchors]):
        raise ValueError("Drape produced nonfinite geometry or moved a protected anchor")
    return final, fitted, dict(report, drape=drape_report, drape_rounds=drape_rounds, shared_groups=[])



def _front_fade(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)

def _front_support(driver, pair, samples, target):
    # Build an upper bound on required forward travel from the actual body.
    # Aggregate the same clearance probes used in the contact pass.
    from v4_shared_drape import surface,normals
    from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates
    points=samples@pair.emit(driver)
    _,_,_,_,n,gap=surface(points,target,normals(target))
    gap=gap+samples.allowed_depth
    u,h,z=points.T
    active=(abs(u)<165)&(h>1070)&(h<1330)&(z>40)&(n[:,2]>.24)&(gap<0)
    if not active.any():return np.zeros_like(driver),np.zeros(len(driver))
    ids=np.flatnonzero(active)
    needed=np.minimum(45.,(-gap[ids]+.35)/np.maximum(.55,n[ids,2]))
    # Smooth the broad support, retaining a local clearance solve for residuals.
    grid=np.zeros((201,201))
    coord=np.rint(np.c_[u[ids]/2+100,(h[ids]-1000)/2]).astype(int)
    np.maximum.at(grid,tuple(coord.T),needed)
    field=gaussian_filter(maximum_filter(grid,size=(25,31)),sigma=(9.,11.))
    u,h,z=driver.T
    gate=_front_fade((h-1070)/65)*_front_fade((1340-h)/65)*_front_fade((175-abs(u))/45)*_front_fade((z-38)/39)
    delta=map_coordinates(field,[u/2+100,(h-1000)/2],order=1)
    shift=np.zeros_like(driver);shift[:,2]=delta*gate
    return shift,gate*_front_fade(delta/4)
def _front_constraints(initial, pair, samples, target, triangles):
    from scipy import sparse
    if not samples.shape[0]:
        return None
    shift,gate=_front_support(initial,pair,samples,target)
    if not gate.any():
        return None
    goal=initial+shift
    edges=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    value=gate[edges].min(1)
    edges=edges[value>0]
    val=np.sqrt(3.*value[value>0])
    D=sparse.csr_matrix((np.column_stack([val,-val]).ravel(),(np.repeat(np.arange(len(edges)),2),edges.ravel())),shape=(len(edges),len(goal)))
    ids=np.flatnonzero(gate>0)
    P=sparse.csr_matrix((np.sqrt(4.*gate[ids]),(np.arange(len(ids)),ids)),shape=(len(ids),len(goal)))
    A=sparse.vstack([D,P],format='csr')
    def guided(contour):
        if contour is None:return A,A@goal
        return sparse.vstack([contour[0],A],format='csr'),np.vstack([contour[1],A@goal])
    return guided


def fit_shared(mesh, features, zones, source_model, atlas, rings, index_maps, groups, labels):
    """Fit each pair to a single driver while keeping its reconstructed layer offsets."""
    pair = SharedPanel(dict(mesh,ringMatch=True), labels, True, groups)
    driver_mesh, graph, driver_analysis = compile_driver(pair, mesh, zones, source_model, groups)
    rest = pair.emit(driver_mesh["position"])
    np.testing.assert_allclose(rest, mesh["position"], rtol=0, atol=1e-7)
    body_faces = atlas["bodyTriangles"]
    source, target = atlas["mappedPosition"][body_faces], atlas["targetPosition"][body_faces]
    driver_rest = driver_mesh["position"]
    seams = positional_pairs(driver_rest, mesh["flatPosition"][pair.active_vertices])
    prediction, _ = predict(driver_rest, rings, 60., "lateral")
    guide = body_guide(driver_rest, prediction, source, target)
    guide = hanging_guide(driver_rest,guide,pair,mesh,labels,driver_analysis,graph,groups,atlas)
    pins = atlas["waist"].driver(pair.active_vertices) if "waist" in atlas else None
    plain = arap(driver_rest, pair.driver_triangles, guide, seams, pins=pins)[0]

    cloth_materials = [int(i) for i, material in features["materialRoles"].items()
                       if material["role"] == "cloth"]
    cloth = np.flatnonzero(np.isin(mesh["sourceMaterial"][mesh["sourceFace"]], cloth_materials))
    contour, detected, chart = fit_contours({**mesh, "position": rest}, cloth_materials, index_maps, pair.emit(plain))
    strips = np.isin(chart[mesh["sourceFace"][pair.active_faces]], [curve[1] for curve in detected if curve[0] == "trim"])
    initial = arap(driver_rest, pair.driver_triangles, guide, seams, pins=pins, contour=pair.mapped_contours(contour, plain),
                   strip_faces=strips)[0] if detected else plain

    triangles = mesh["triangles"]
    weld = np.unique(np.c_[mesh["flatPosition"], rest].round(4), axis=0, return_inverse=True)[1][triangles]
    source_gap = atlas["vanilla"].gap(mesh["flatPosition"][triangles[cloth]].mean(axis=1))
    target = contact_surface(atlas)
    fitted_gap = signed_samples(pair.emit(initial)[triangles[cloth]].mean(axis=1), target)
    sample_faces = cloth[(source_gap >= -.25) & (fitted_gap < 1.3)]
    samples = samples_for(sample_faces, mesh["flatPosition"], triangles, atlas["vanilla"])

    # Resolve broad chest support with the contact rows before exporting.
    front = (_front_constraints(initial, pair, samples, target, pair.driver_triangles)
             if atlas.get("wide_front") else None)

    def update(positions, rows):
        mapped = pair.mapped_contours(contour, positions)
        if front is not None:
            mapped = front(mapped)
        return arap(driver_rest, pair.driver_triangles, guide, seams, pins=pins,
                    contour=mapped,
                    contact=rows, initial=positions, iterations=24)[0]

    fitted, clearance = contact_pass(pair, initial, rest, rest, weld, samples, target, 5, update)
    details = {}
    final, _, drape, rounds = wrap_shared(details)(
        pair=pair, mesh=mesh, driver_mesh=driver_mesh, graph=graph, driver_analysis=driver_analysis,
        analysis=zones, labels=labels, groups=groups, fitted=fitted, source_body=atlas["vanilla"], target_body=target,
        cloth=cloth, weld=weld)
    if not np.isfinite(final).all():
        raise ValueError("Shared drape produced nonfinite positions")
    return final, pair.emit(fitted), dict(clearance_rounds=clearance, drape=drape, drape_rounds=rounds,
                                        trim_curves=sum(c[0]=="trim" for c in detected),
                                        stitch_curves=sum(c[0]=="stitch" for c in detected),
                                        shared_groups=groups, driver=details, wide_front=front is not None)

def hanging_guide(points, guide, pair, mesh, labels, analysis, graph, groups, atlas):
    """Fade body-following ring motion where the source skirt leaves the body."""
    from v4_shared_drape import hanging_zones, infer_transition, fade
    hanging = set(hanging_zones({'position':points,'triangles':pair.driver_triangles}, analysis, graph)[0])
    targets = [g for g in groups if hanging.intersection(g['host_zones'])]
    if len(targets) != 1:
        return guide
    host = targets[0]['host_zones']
    faces = mesh['triangles'][np.isin(labels,host)]
    supports = np.concatenate([np.asarray(analysis['zones'][z]['support']['points']) for z in host])
    limits = infer_transition(mesh['flatPosition'], faces, atlas['vanilla'], supports[:,1])
    if limits is None:
        return guide
    top,bottom,_ = limits
    span = top-bottom
    if span <= 80.:
        return guide
    # Match the original silhouette across long, loose transitions. Leave
    # headroom for clearance and fade the correction outside the host span.
    selected = np.unique(pair.driver_triangles[np.isin(labels[pair.active_faces],host)])
    if not len(selected):
        return guide
    lo = points[selected,1].min()
    region = (points[:,1] < top) & (points[:,1] > lo)
    from scipy.spatial import cKDTree
    region &= cKDTree(points[selected]).query(points)[0] < 25.
    if not region.any():
        return guide
    direction = points[region][:,[0,2]]
    direction /= np.linalg.norm(direction,axis=1)[:,None].clip(1.)
    shift = (guide[region]-points[region])[:,[0,2]]
    radial = np.maximum(0.,(shift*direction).sum(1))
    clearance = signed_samples(guide[region],contact_surface(atlas))
    room = np.maximum(0.,clearance-3.)
    gain = fade((span-80.)/70.)*fade((top-points[region,1])/(.65*span))*fade((points[region,1]-lo)/span)
    delta = np.minimum(.80*radial,room)*gain
    result = guide.copy()
    result[np.ix_(region,[0,2])] -= delta[:,None]*direction
    return result


def guide_long_sheets(mesh, zones, rest, guide):
    # Preserve source panel detail by filtering only the displacement.
    from v4_shared_drape import coherent_motion, fade
    from scipy.spatial import cKDTree
    weight = np.zeros(len(rest))
    for zone in zones["zones"]:
        if zone.get("effectiveModel", zone["model"]) != "supported-sheet":
            continue
        ids = np.unique(mesh["triangles"][np.isin(mesh["sourceFace"],zone["sourceFaces"])])
        if not len(ids):
            continue
        height = rest[ids,1]
        span = np.ptp(height)
        if span < 320.:
            continue
        weight[ids] = np.maximum(weight[ids], fade((height.max()-height)/min(180., span*.45)))
    if not weight.any() or np.prod(np.ptp(rest,axis=0)/52.+8.) > 2000000:
        return guide
    # Give coincident lining, ornaments and seams the same change of guide.
    ids = np.flatnonzero(weight)
    distance, owner = cKDTree(rest[ids]).query(rest)
    weight = np.maximum(weight, weight[ids[owner]] * fade(1.-distance/24.))
    smooth = coherent_motion(mesh, rest, guide, np.zeros(len(rest),bool), spacing=52.)
    return guide + (smooth-guide)*weight[:,None]
