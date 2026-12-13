"""V4 worker for fresh source models and the selected AF body."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from garment_zones import analyze, read_body_map
from v4_adaptive_source import prepare_source
from native_rings import prepare_rings
from v4_deformation import face_cross
from v4_attachments import transport
from v4_native import stage_native
from v4_local_contact import packed, repair
from v4_quality import audit, compute_seams
from v4_ring_fit import fit_with_drape
from zone_surfaces import read_source


def validate_mesh(mesh, source, seam_links):
    """Gate structural damage while leaving visual quality to the tester."""
    p, t = mesh["position"], mesh["triangles"]
    if (p.shape != source["position"].shape or t.ndim != 2 or t.shape[1] != 3 or
            not len(t) or t.min() < 0 or t.max() >= len(p)):
        raise ValueError("V4 candidate has invalid vertex or triangle addresses")
    if mesh["uv"].shape != (len(t), 3, 2) or not all(
            np.isfinite(mesh[field]).all() for field in ("position", "uv", "sourceBarycentric")):
        raise ValueError("V4 candidate has invalid geometry or UV coordinates")
    for field in ("triangles", "sourceFace", "sourceBarycentric"):
        if not np.array_equal(mesh[field], source[field]):
            raise ValueError("V4 candidate changed reconstructed native lineage")
    source_area = np.linalg.norm(face_cross(source["position"], t), axis=1)
    area = np.linalg.norm(face_cross(p, t), axis=1)
    if ((source_area > 1.e-10) & (area <= 1.e-10)).any():
        raise ValueError("V4 candidate collapsed a previously valid face")
    a, b = seam_links.T
    gap_change = (p[a]-p[b]) - (source["position"][a]-source["position"][b])
    if np.linalg.norm(gap_change, axis=1).max(initial=0.) > .001:
        raise ValueError("V4 candidate changed a matching seam offset")


def orientation_count(stock, position):
    triangles = stock["triangles"]
    cross = face_cross(stock["position"], triangles)
    current = face_cross(position, triangles)
    return int(np.count_nonzero(np.einsum("ij,ij->i", cross, current) <= 0.))


def load_index_maps(config):
    """Read the job-local decoded BGRA maps, keyed by source material slot."""
    maps = {}
    entries = config.get("indexMaps")
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or not all(k in entry for k in ("slot", "width", "height")):
            continue
        slot, w, h = (entry[k] for k in ("slot", "width", "height"))
        if not all(type(x) is int for x in (slot,w,h)) or slot < 0 or min(w,h)<1 or max(w,h)>8192:
            continue
        path = Path(config["assets"]) / f"index-{slot}.bgra"
        try:
            if path.stat().st_size == w*h*4:
                maps[slot] = np.fromfile(path, dtype=np.uint8, count=w*h*4).reshape(h,w,4)
        except (OSError, ValueError) as error:
            print("Index texture unavailable", slot, str(error), flush=True)
    return maps


def run_candidate(config, output, index_maps=None, *, movement=None):
    """Generate and audit one candidate using the live worker's request data."""
    output = Path(output)
    output.mkdir(parents=True)
    stages = {}
    start = previous = perf_counter()

    def mark(stage):
        nonlocal previous
        now = perf_counter()
        stages[stage] = now - previous
        previous = now

    snapshot = config["snapshot"]
    source = read_source(snapshot)
    # Static driver-only root hints would hide independent hanging sheets
    # before V4 pairs them. Keep structural carriers and let V4 drive the roots.
    zones, source_geometry = analyze(source, read_body_map(config["zoneBodyReference"]), infer_body_carriers=False)
    import assembly_analysis
    import nested_assembly
    from compare_af_bases import closest_surface
    from v4_surface_review import restore_assemblies, surface_review
    parents = assembly_analysis.attach(zones)
    nested_assembly.attach_nested(zones, source, parents, closest_surface)
    import rigid_shell
    start_detection = perf_counter()
    shells = rigid_shell.detect(source,zones)
    print("Rigid detection", shells, perf_counter()-start_detection, flush=True)
    mark("source_analysis")
    with np.load(config["bodyAtlas"]) as body:
        atlas = {field: body[field] for field in ("mappedPosition", "targetPosition", "bodyTriangles")}
        if "contactExtras" in body:
            atlas["contactExtras"] = body["contactExtras"]
    rings = prepare_rings(config, atlas)
    mark("body_rings")
    geometry = output / "v4-working"
    from waist_interface import load_waist
    waist = load_waist(config)
    panels = []
    prepare_source(snapshot, config["assets"], zones, atlas, rings, geometry, panels=panels, waist=waist)
    if waist is not None and len(waist.ids):
        atlas["waist"] = waist
        config = dict(config, waistAddresses=waist.export())
    else:
        waist = None
    with np.load(geometry / "reconstruction/normal-map-reference.npz") as archive:
        high = dict(archive)
    features = json.loads((geometry / "analysis.json").read_text(encoding="utf-8"))
    if panels:
        panel = panels[0]
        high['position'][panel.free] = panel.base[panel.free]
    neutral_moves = restore_assemblies(high, zones, high["position"])
    if waist:
        waist.project(high["position"])
    mark("adaptive_reconstruction")

    if index_maps is None:
        index_maps = load_index_maps(config)
    position, prefit, fit_report = fit_with_drape(high, features, zones, source, atlas, rings, index_maps)
    position, fit_report["attachments"] = transport(high, position, prefit, zones, atlas, fit_report)
    from v4_supported_overlap import transport_overlaps
    position, fit_report["attachments"]["overlap"] = transport_overlaps(high, position, zones, fit_report)
    fit_report["index_map_slots"] = sorted(index_maps)
    if waist:
        waist.project(position)
        fit_report["waistSegments"] = len(waist.segments)
    mark("rings_and_drape")
    from v4_overlap import apply, face_zones
    original, original_fit = high, position
    high, position, overlay = apply(high, position, prefit, zones, fit_report)
    handoff = (fit_report.get('drape') or {}).get('automaticHandoff')
    if handoff and panels and high is original:
        position = panel.handoff(high['position'], position, handoff['preserve_above_source_y_mm'],
                                 handoff['full_drape_below_source_y_mm'])
    from linked_panels import resolve
    position = resolve(high, position, zones, features, atlas, fit_report)
    fit_report['sharedReconstruction'] = bool(panels)
    fit_report["overlay"] = overlay
    fit_report["assembly_clearance"] = dict(neutral=neutral_moves, fitted=restore_assemblies(high, zones, position))
    mesh = {field: high[field] for field in ("triangles", "sourceFace", "sourceBarycentric", "uv")}
    mesh["position"] = position
    mesh["position"], links = compute_seams(high, mesh)
    if waist:
        waist.check(mesh["triangles"])
        waist.project(mesh["position"])
    if high is not original:
        # A matched partition can still fold at a shared boundary. Compare
        # closed seams on both topologies before accepting the new one.
        flags = orientation_count(high, mesh["position"])
        if flags:
            base, base_links = compute_seams(original, dict(position=original_fit, triangles=original["triangles"]))
            previous_flags = orientation_count(original, base)
            if flags > previous_flags:
                fit_report["overlay"] = dict(skipped="orientation regression", attempted=overlay,
                                             original_flags=previous_flags, refined_flags=flags)
                high, links = original, base_links
                mesh = {field: high[field] for field in ("triangles", "sourceFace", "sourceBarycentric", "uv")}
                mesh["position"] = base
    if overlay.get("coupled_fallback"):
        from v4_layer_barrier import guard
        skin = np.array([features['materialRoles'][str(int(key))]['role']=='skin'
                         for key in high['sourceMaterial']])[high['sourceFace']]
        mesh["position"] = guard(high, mesh["position"], face_zones(high,zones), fit_report, links[1], skin)
    if waist:
        waist.project(mesh["position"])
    mark("overlap_and_seam_closure")
    validate_mesh(mesh, high, links[2])
    # The audit and local search must see the same model-space precision
    # as the exported draw, including intersections introduced by rounding.
    packed_mesh = {**mesh, "position": packed(mesh["position"])}
    report, addresses = audit(packed_mesh, high, features, zones, atlas, with_addresses=True)
    mark("seams_and_exterior_audit")
    repaired_position, repaired_report = repair(mesh, high, features, zones, atlas, report, addresses, links, fit_report)
    if waist and np.any(np.linalg.norm(repaired_position[waist.ids]-waist.fixed,axis=1)>.0002):
        waist.project(repaired_position)
        repaired_report = audit(dict(mesh,position=packed(repaired_position)), high, features, zones, atlas)
    repaired = {**mesh, "position": repaired_position}
    try:
        validate_mesh(repaired, high, links[2])
    except ValueError as error:
        fit_report["repairRejection"] = str(error)
    else:
        mesh, report = repaired, repaired_report
    mark("bounded_contact")
    fit_report["rigid_shells"] = []
    for item in shells:
        proposed, detail = rigid_shell.place(high, zones, item, mesh["position"])
        fit_report["rigid_shells"].append(dict(**item, **detail))
        print("Rigid placement",detail,flush=True)
        if "skipped" not in detail:
            mesh = dict(mesh, position=proposed)
    if waist:
        waist.project(mesh["position"])
    mark("rigid_placement")
    validate_mesh(mesh, high, links[2])
    current = packed(mesh["position"])
    report, before = audit(dict(mesh, position=current), high, features, zones, atlas, with_addresses=True)
    mark("verification")
    from residual_patch import improves, propose
    ids = [i for item in shells for i in item['members']]
    candidate = propose(high,zones,features,current,before,ids,atlas)
    mark("local_solve")
    if waist and candidate is not current:
        candidate[waist.ids] = current[waist.ids]
    if candidate is not current:
        validate_mesh(dict(mesh, position=candidate), high, links[2])
        after, adr = audit(dict(mesh,position=candidate),high,features,zones,atlas,with_addresses=True)
        if improves(report, before, after, adr):
            mesh = dict(mesh,position=candidate)
            fit_report['before_patch']=report
            report = after
    mark("local_verification")
    review = surface_review(high, zones, packed(mesh["position"]))
    report["surface_review"] = review
    from shared_panel import review as source_review
    report['source_review'] = source_review(high, packed(mesh['position']), fit_report['rigid_shells'])
    report["review_required"] = bool(review or report['source_review'])
    if review:
        print("V4 REVIEW: newly buried surfaces", json.dumps(review), flush=True)
    mark("surface_review")
    np.savez_compressed(output / "candidate.npz", **mesh)
    result = dict(quality=report, fit=fit_report, stages=stages)
    result["bodyBinding"] = stage_native(config, output, source, zones, high, high["position"], mesh, features)
    if movement is not None:
        movement.update(analysis=zones, geometry=source_geometry)
    mark("native_staging")
    result["seconds"] = perf_counter() - start
    (output / "v4-candidate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
