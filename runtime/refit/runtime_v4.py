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


def align_twins(high, features, pinned=()):
    """Share positions on split backfaces without changing render topology.

    Reverse copies can straddle rounding boundaries in the native model.
    Wait until reconstruction is complete so separate authored normals
    still contribute to curvature and to the clearance constraints.
    """
    from scipy.spatial import cKDTree
    from garment_topology import opposite_faces
    t, sf = high["triangles"], high["sourceFace"]
    flat, rest = high["flatPosition"], high["position"]
    sheets = np.asarray(features["sourceSheets"])
    labels = sheets[sf]
    native = high["sourcePosition"]
    mids = native.mean(axis=1)
    dist, idx = cKDTree(mids).query(mids, k=3)
    other = np.where(idx[:, 0] == np.arange(len(native)), idx[:, 1], idx[:, 0])
    a = np.flatnonzero((dist[:, 1] <= .001) & (dist[:, 2] > .001) &
                       (np.arange(len(native)) < other))
    b = other[a]
    order = np.array([[0,2,1], [1,0,2], [2,1,0]])
    delta = np.linalg.norm(native[a,None] - native[b][:,order], axis=3)
    matched = delta.max(axis=2).min(axis=1) <= .001
    groups = np.unique(np.sort(np.c_[sheets[a[matched]], sheets[b[matched]]], axis=1), axis=0)
    locked = np.zeros(len(rest), bool)
    locked[np.asarray(pinned, dtype=int)] = True
    skin = np.array([features['materialRoles'][str(int(i))]['role'] == 'skin'
                     for i in high['sourceMaterial']])[sf]
    locked[t[skin]] = True
    count = 0
    for left, right in groups:
        if left == right:
            continue
        mask = (labels == left) | (labels == right)
        faces = t[mask]
        if any(np.unique(high[key][sf[mask]]).size != 1 for key in ('sourceMesh','sourceMaterial')):
            continue
        u, v = (np.unique(t[labels == k]) for k in (left, right))
        if not len(u) or len(u) != len(v) or locked[u].any() or locked[v].any():
            continue
        d, j = cKDTree(flat[v]).query(flat[u])
        # Require a common knot, no distinct authored gap and a bijection.
        if d.max() > .002 or len(np.unique(j)) != len(u) or d.min() >= 1.e-5:
            continue
        v = v[j]
        separate = u != v
        if not separate.any():
            continue
        canonical = np.arange(len(rest))
        canonical[v] = u
        i, _, _ = opposite_faces(canonical[faces], np.zeros(len(faces), int))
        if 2 * len(i) != len(faces):
            continue
        u, v = u[separate], v[separate]
        if np.intersect1d(u, v).size:
            continue
        # Existing seam constraints can already carry sub-tolerance gaps.
        if np.linalg.norm(rest[u] - rest[v], axis=1).max() <= .08:
            continue
        merged = rest.copy()
        merged[u] = merged[v] = (rest[u] + rest[v]) * .5
        touched = t[np.isin(t, np.r_[u,v]).any(axis=1)]
        if (np.einsum("ij,ij->i", face_cross(merged,touched), face_cross(flat,touched)) <= 0).any():
            continue
        rest[u] = rest[v] = merged[u]
        flat[u] = flat[v] = (flat[u] + flat[v]) * .5
        locked[u] = locked[v] = True
        count += len(u)
    return count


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
    from v4_shared_drape import DivergentContact
    for strict_reverse in (False, True):
        waist = load_waist(config)
        panels = []
        prepare_source(snapshot, config["assets"], zones, atlas, rings, geometry, panels=panels, waist=waist,
                       strict_reverse=strict_reverse)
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
        twin_count = align_twins(high, features, features.get("waistPins", ()))
        neutral_moves = restore_assemblies(high, zones, high["position"])
        if waist:
            waist.project(high["position"])
        mark("adaptive_reconstruction")

        if index_maps is None:
            index_maps = load_index_maps(config)
        try:
            position, prefit, fit_report = fit_with_drape(high, features, zones, source, atlas, rings, index_maps)
            break
        except DivergentContact as exc:
            if strict_reverse:
                raise
            print("Rebuilding divergent shared panels with native aliases", exc, flush=True)
            geometry.rename(output / "v4-divergent")
            atlas.pop("waist", None)
            config = {k: v for k, v in config.items() if k != "waistAddresses"}
            mark("divergent_contact")
            stages["first_reconstruction"] = stages.pop("adaptive_reconstruction")
    fit_report["strictReverseRetry"] = strict_reverse
    position, fit_report["attachments"] = transport(high, position, prefit, zones, atlas, fit_report)
    from v4_supported_overlap import transport_overlaps
    position, fit_report["attachments"]["overlap"] = transport_overlaps(high, position, zones, fit_report)
    fit_report["sharedReversePositions"] = twin_count
    fit_report["index_map_slots"] = sorted(index_maps)
    if waist:
        waist.project(position)
        fit_report["waistSegments"] = len(waist.segments)
    mark("rings_and_drape")
    from v4_overlap import apply, face_zones
    from linked_panels import resolve
    original, original_fit = high, position
    handoff = (fit_report.get('drape') or {}).get('automaticHandoff')

    def close(surface, fitted):
        # Both topologies must reach the same boundary state before comparing
        # orientation. Otherwise rejecting the overlay silently drops the
        # waist handoff and assembly clearance from the saved fit.
        if handoff and panels and surface is original:
            proposed = panel.handoff(surface['position'], fitted, handoff['preserve_above_source_y_mm'],
                                   handoff['full_drape_below_source_y_mm'])
            # Keep the shared driver's existing transition when smoothing
            # across the waist would pull separate panels through each other.
            if proposed is not fitted:
                from v4_ring_contact import new_layer_pairs
                rest, tri = surface['position'], surface['triangles']
                weld = np.unique(np.c_[surface['flatPosition'],rest].round(4),axis=0,
                                 return_inverse=True)[1].ravel()[tri]
                changed = np.flatnonzero(np.any(proposed[tri]!=fitted[tri],axis=(1,2)))
                def contacts(x):
                    return len(new_layer_pairs(x,tri,weld,rest,rest,changed))
                before, after = contacts(fitted), contacts(proposed)
                fit_report['waistHandoffContacts'] = [before, after]
                if after <= before and orientation_count(surface,proposed) <= orientation_count(surface,fitted):
                    fitted = proposed
        fitted = resolve(surface, fitted, zones, features, atlas, fit_report)
        moved = restore_assemblies(surface, zones, fitted)
        model = {key: surface[key] for key in ("triangles", "sourceFace", "sourceBarycentric", "uv")}
        model["position"], seams = compute_seams(surface, dict(position=fitted, triangles=model["triangles"]))
        if waist:
            waist.check(model["triangles"])
            waist.project(model["position"])
        return model, seams, moved

    high, position, overlay = apply(high, position, prefit, zones, fit_report)
    mesh, links, fitted_moves = close(high, position)
    if high is not original:
        flags = orientation_count(high, mesh["position"])
        if flags:
            base, base_links, base_moves = close(original, original_fit)
            previous_flags = orientation_count(original, base["position"])
            if flags > previous_flags:
                overlay = dict(skipped="orientation regression", attempted=overlay,
                               original_flags=previous_flags, refined_flags=flags)
                high, mesh, links, fitted_moves = original, base, base_links, base_moves
    fit_report['sharedReconstruction'] = bool(panels)
    fit_report["overlay"] = overlay
    fit_report["assembly_clearance"] = dict(neutral=neutral_moves, fitted=fitted_moves)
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
    audited = packed_mesh["position"]
    repaired_position, repaired_report, repaired_ids = repair(mesh, high, features, zones, atlas, report, addresses, links, fit_report, include_addresses=True)
    if waist and np.any(np.linalg.norm(repaired_position[waist.ids]-waist.fixed,axis=1)>.0002):
        waist.project(repaired_position)
        repaired_report, repaired_ids = audit(dict(mesh,position=packed(repaired_position)), high, features, zones, atlas, with_addresses=True)
    repaired = {**mesh, "position": repaired_position}
    try:
        validate_mesh(repaired, high, links[2])
    except ValueError as error:
        fit_report["repairRejection"] = str(error)
    else:
        if repaired_report is not report:
            audited = packed(repaired_position)
        mesh, report, addresses = repaired, repaired_report, repaired_ids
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
    # Reuse the accepted contact audit only at identical export precision.
    before = addresses
    if not np.array_equal(current,audited):
        report, before = audit(dict(mesh, position=current), high, features, zones, atlas, with_addresses=True)
    mark("verification")
    from residual_patch import improves, propose
    ids = [i for item in shells for i in item['members']]
    candidate = propose(high,zones,features,current,before,ids,atlas)
    mark("local_solve")
    if waist and candidate is not current:
        candidate[waist.ids] = current[waist.ids]
    if candidate is not current and not np.array_equal(candidate,current):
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
    np.savez(output / "candidate.npz", **mesh)
    result = dict(quality=report, fit=fit_report, stages=stages)
    result["bodyBinding"] = stage_native(config, output, source, zones, high, high["position"], mesh, features)
    if movement is not None:
        movement.update(analysis=zones, geometry=source_geometry)
    mark("native_staging")
    result["seconds"] = perf_counter() - start
    (output / "v4-candidate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
