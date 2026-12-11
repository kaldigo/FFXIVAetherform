"""One source-driven preparation, fit and supported-surface refinement.

This module has no garment registrations. It operates on the incoming source
analysis and retains the completed fit when an optional refinement is declined.
It never dispatches to another fitting solver.
"""
import json
import time
from pathlib import Path
import numpy as np


def save_mesh(path, mesh):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.contacts.tmp.npz')
    try:
        np.savez_compressed(temporary, **mesh)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_contacts(prepared, config, report_folder):
    from applied_carrier_scaffold import apply as carrier_scaffold
    from reconstruction_source_order_guard import repair
    from native_variant_contacts import read_context
    from garment_shading import corner_normals
    import zone_layers

    prepared = Path(prepared)
    report_folder = Path(report_folder)
    report_folder.mkdir(parents=True, exist_ok=True)
    mesh = dict(np.load(prepared / 'source.npz'))
    zones = json.loads((prepared / 'zones.json').read_text())
    face_zone = np.load(prepared / 'constraint-graph.npz')['faceZone']
    original = {name: value.copy() for name, value in mesh.items()}
    triangles = mesh['triangles']
    skin = np.array([zones['zones'][z].get('effectiveModel', zones['zones'][z]['model']) == 'skin'
                     for z in face_zone])
    skin_vertices = np.unique(triangles[skin])
    source_normals = original['normal']
    skin_normals = source_normals[skin] if source_normals.ndim == 3 else source_normals[triangles[skin]]

    mesh, carrier_report = carrier_scaffold(mesh, zones, face_zone)
    coexist, visibility = read_context(config['snapshot'], config.get('nativeVisibilityStates', []))
    submesh = mesh['sourceSubmesh'][mesh['sourceFace']]

    def co_visible(pairs):
        keep = np.ones(len(pairs), bool)
        if len(coexist):
            known = ((submesh[pairs] >= 0) & (submesh[pairs] < len(coexist))).all(1)
            indices = np.flatnonzero(known)
            keep[indices] = coexist[submesh[pairs[indices, 0]], submesh[pairs[indices, 1]]]
        return keep

    position, order_report = repair(mesh, zones, face_zone, zone_layers.quadratic,
                                    pair_mask=co_visible)
    from shared_source_contours import restore as restore_source_contours
    coherent, coherence = restore_source_contours(dict(mesh, position=position))
    position = coherent['position']
    order_report['physicalCopyCoherence'] = coherence
    np.testing.assert_array_equal(position[skin_vertices], original['position'][skin_vertices])
    np.testing.assert_array_equal(position[mesh['fixedNativeVertex']],
                                  original['position'][mesh['fixedNativeVertex']])
    mesh['position'] = position
    normals = corner_normals(mesh, position, ~skin)
    normals[skin] = skin_normals
    mesh['normal'] = normals
    for name in original:
        if name not in ['position', 'normal']:
            np.testing.assert_array_equal(mesh[name], original[name])
    save_mesh(prepared / 'source.npz', mesh)
    report = dict(carriers=carrier_report, sourceOrder=order_report,
                  nativeVisibility=visibility, skinPositionsAndNormalsPreserved=True,
                  topologyUvAndMovementUnchanged=True)
    (report_folder / 'report.json').write_text(json.dumps(report, indent=2))
    return mesh, zones, report


def install(config, case):
    """Install once, after the existing worker's geometry wrappers are configured."""
    import zone_refit
    from reserved_contact_feasibility import install as reserve_feasibility
    from static_contours_in_physical_stage import install as static_contours
    from retain_geometric_gap_spacing import install as retain_gaps
    from refinement_witness_rows import install as reference_witnesses
    from refine_supported_surfaces import refine

    case = Path(case).resolve()
    original = zone_refit.refit
    # The ordinary runtime path already projects source boundary offsets and
    # checks finite layer order. Additional metric retention and supported
    # refinement remain explicit experiments until their combined regression
    # is accepted; they must not reject otherwise valid ordinary refits.
    experimental_layers = bool(config.get('experimentalLayerRefinement', False))

    def refit(prepared, atlas, output, *args, **kwargs):
        started = time.perf_counter()
        prepared = Path(prepared).resolve()
        prepared.relative_to(case)
        output = Path(output)
        reserve_feasibility()
        mesh, zones, preparation = prepare_contacts(prepared, config, case / 'source-contact-preparation')
        graph = zone_refit.load_graph(prepared)
        contours = static_contours(mesh, graph=graph)
        if experimental_layers:
            retain_gaps(case / 'retained-source-spacing', minimum_only=True)
        fit_started = time.perf_counter()
        from native_corner_provenance import install as native_corner_source
        from physical_contact_resolution import install as contact_resolution
        corner_provenance,restore_corner_source=native_corner_source(mesh)
        restore_resolution=lambda:None
        try:
            restore_resolution=contact_resolution(mesh,case/'contact-resolution')
            result = original(prepared, atlas, output, *args, **kwargs)
        finally:
            restore_resolution()
            restore_corner_source()
        resolution_audit=json.loads((case/'contact-resolution/evidence.json').read_text())
        budget_pairs={tuple(sorted(row['faces'])) for row in resolution_audit['subResolutionContacts']}
        crossings=result.get('crossings',{})
        prior_precision=crossings.get('nativePrecisionJoinContacts',[])
        crossings['subResolutionContacts']=[pair for pair in prior_precision if tuple(sorted(pair)) in budget_pairs]
        crossings['nativePrecisionJoinContacts']=[pair for pair in prior_precision if tuple(sorted(pair)) not in budget_pairs]
        if 'crossings' in result:crossings['declaredContactResolutionMm']=resolution_audit['declaredContactResolutionMm']
        fit_seconds = time.perf_counter() - fit_started
        refinement = dict(skipped=True, accepted=False,
                          reason=('Additional layer refinement not requested' if not experimental_layers
                                  else 'A declined full fit cannot become a contact-history reference'))
        if result.get('geometryAcceptance', False) and experimental_layers:
            graph = zone_refit.load_graph(prepared)
            graph['pairedSupports'] = result['solve'].get('pairedSupportDrivers', [])
            binding = dict(np.load(output / 'bindings.npz'))
            finished = dict(np.load(output / 'zone-candidate/mesh.npz'))
            save_mesh(case / 'supported-refinement/full-fit-reference.npz', finished)
            before = np.load(output / 'stage-trace.npz')['beforeCoupledClearance']
            initial = np.load(output / 'initial-body-field/mesh.npz')['position']
            cloth = dict(np.load(output / 'cloth-layer-witnesses.npz'))
            witnesses, restore = reference_witnesses(finished['position'])
            try:
                _, refinement = refine(mesh, finished['position'], before, initial,
                                       binding, zones, graph, result['solve'], cloth,
                                       case / 'supported-refinement', finished_mesh=finished,
                                       allow_existing_contact_motion=True)
            finally:
                restore()
            (case / 'supported-refinement/witness-planes.json').write_text(
                json.dumps(witnesses.report(), indent=2))
            if refinement.get('accepted', False):
                refined = dict(np.load(case / 'supported-refinement/output/zone-candidate/mesh.npz'))
                save_mesh(output / 'zone-candidate/mesh.npz', refined)
        result['analyzedContacts'] = dict(preparation=preparation, staticContours=contours,
                                         experimentalLayerRefinementEnabled=experimental_layers,
                                         contactResolution=dict(evidence=str(case/'contact-resolution/evidence.json'),declaredAccuracyMm=1e-3,rawIntersectionsRetained=True),
                                         nativeCornerSource=dict(originalNativeHintCalls=corner_provenance.replaced,existingPrecisionPredicateUnchanged=True),
                                         fullFitSeconds=fit_seconds, refinement=refinement,
                                         totalSeconds=time.perf_counter() - started,
                                         otherSolverUsed=False)
        (output / 'result.json').write_text(json.dumps(result, indent=2))
        return result

    zone_refit.refit = refit
