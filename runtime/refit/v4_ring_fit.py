"""Initial V4 fit from one analyzed, reconstructed garment."""
import numpy as np

from v4_adaptive_source import body_guide
from v4_body_rings import predict
from v4_deformation import contact_surface, arap, positional_pairs, signed_samples
from v4_shared_drape import SharedPanel, compile_driver, contact_pass, find_pairs, route_compiled, solve_drape_contacts, wrap_shared
from zone_constraints import compile_constraints
from v4_ring_contact import clearance, samples_for
from v4_source_contours import constraints, strip_rails, texture_curves, uv_charts


def fit_base(mesh, analysis, atlas, rings, index_maps=None):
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
    samples = samples_for(sample_faces, mesh["flatPosition"], triangles, atlas["vanilla"])
    fitted, contact = clearance(rest, triangles, guide, candidate, seams, contour, samples, target, weld, pins=pins)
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
        return fit_shared(mesh, features, zones, source_model, atlas, rings, index_maps, groups, labels)

    fitted, cloth, sample_faces, weld, report = fit_base(mesh, features, atlas, rings, index_maps)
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
        nearby = moving[signed_samples(proposed[triangles[moving]].mean(axis=1), target) < 3.]
        drape_samples = samples_for(np.union1d(sample_faces, nearby), mesh["flatPosition"], triangles, atlas["vanilla"])
        final = solve_drape_contacts(fitted, proposed, anchors, triangles, weld, rest, drape_samples,
                                     target, drape_rounds) if drape_samples.shape[0] else proposed
    if not np.isfinite(final).all() or not np.array_equal(final[anchors], fitted[anchors]):
        raise ValueError("Drape produced nonfinite geometry or moved a protected anchor")
    return final, fitted, dict(report, drape=drape_report, drape_rounds=drape_rounds, shared_groups=[])


def fit_shared(mesh, features, zones, source_model, atlas, rings, index_maps, groups, labels):
    """Fit each pair to a single driver while keeping its reconstructed layer offsets."""
    pair = SharedPanel(mesh, labels, True, groups)
    driver_mesh, graph, driver_analysis = compile_driver(pair, mesh, zones, source_model, groups)
    rest = pair.emit(driver_mesh["position"])
    np.testing.assert_allclose(rest, mesh["position"], rtol=0, atol=1e-7)
    body_faces = atlas["bodyTriangles"]
    source, target = atlas["mappedPosition"][body_faces], atlas["targetPosition"][body_faces]
    driver_rest = driver_mesh["position"]
    seams = positional_pairs(driver_rest, mesh["flatPosition"][pair.active_vertices])
    prediction, _ = predict(driver_rest, rings, 60., "lateral")
    guide = body_guide(driver_rest, prediction, source, target)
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

    def update(positions, rows):
        return arap(driver_rest, pair.driver_triangles, guide, seams, pins=pins,
                    contour=pair.mapped_contours(contour, positions),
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
                                        shared_groups=groups, driver=details)
