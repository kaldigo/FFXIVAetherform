"""V4 worker for fresh source models and the selected AF body."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from garment_zones import analyze, read_body_map
from v4_adaptive_source import prepare_source
from v4_body_rings import build_rings
from v4_deformation import face_cross
from v4_attachments import transport
from v4_native import stage_native
from v4_local_contact import repair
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


def run_candidate(config, output, index_maps=None):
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
    zones, _ = analyze(source, read_body_map(config["zoneBodyReference"]))
    mark("source_analysis")
    with np.load(config["bodyAtlas"]) as body:
        atlas = {field: body[field] for field in ("mappedPosition", "targetPosition", "bodyTriangles")}
    rings = build_rings(atlas)
    mark("body_rings")
    geometry = output / "v4-working"
    prepare_source(snapshot, config["assets"], zones, atlas, rings, geometry)
    with np.load(geometry / "reconstruction/normal-map-reference.npz") as archive:
        high = dict(archive)
    features = json.loads((geometry / "analysis.json").read_text(encoding="utf-8"))
    mark("adaptive_reconstruction")

    position, prefit, fit_report = fit_with_drape(high, features, zones, source, atlas, rings, index_maps)
    position, fit_report["attachments"] = transport(high, position, prefit, zones, atlas, fit_report)
    mesh = {field: high[field] for field in ("triangles", "sourceFace", "sourceBarycentric", "uv")}
    mesh["position"] = position
    mark("rings_and_drape")
    mesh["position"], links = compute_seams(high, mesh)
    validate_mesh(mesh, high, links[2])
    report, addresses = audit(mesh, high, features, zones, atlas, with_addresses=True)
    mark("seams_and_exterior_audit")
    repaired_position, repaired_report = repair(mesh, high, features, zones, atlas, report, addresses, links, fit_report)
    repaired = {**mesh, "position": repaired_position}
    try:
        validate_mesh(repaired, high, links[2])
    except ValueError as error:
        fit_report["repairRejection"] = str(error)
    else:
        mesh, report = repaired, repaired_report
    mark("bounded_contact")
    np.savez_compressed(output / "candidate.npz", **mesh)
    result = dict(quality=report, fit=fit_report, stages=stages)
    result["bodyBinding"] = stage_native(config, output, source, zones, high, high["position"], mesh, features)
    mark("native_staging")
    result["seconds"] = perf_counter() - start
    (output / "v4-candidate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
