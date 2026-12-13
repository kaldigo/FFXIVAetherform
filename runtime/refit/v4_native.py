"""Stage an accepted V4 candidate for native movement and model export."""
import json
from pathlib import Path

import numpy as np

from garment_analysis import digest
from garment_shading import corner_normals
from garment_topology import native_vertex_ids, weld_garment
from native_lineage import preserve_mesh
from zone_binding import bind
from zone_constraints import compile_constraints


def stage_native(config, case, source, zones, source_mesh, source_positions, candidate, features):
    """Preserve every adaptive cell and reuse the existing native writer contract."""
    case = Path(case)
    geometry = case / "geometry"
    high = {**source_mesh}
    high.update(position=source_positions, triangles=candidate["triangles"], sourceFace=candidate["sourceFace"],
                sourceBarycentric=candidate["sourceBarycentric"], uv=candidate["uv"])
    addresses = high["sourceBarycentric"]
    parents = high["sourceFace"]
    high["weights"] = addresses @ source_mesh["sourceWeights"][parents]
    high["group"] = source_mesh["sourceGroups"][parents]
    _, native_triangles = weld_garment(high)
    high["sourceNativeVertex"] = native_vertex_ids(native_triangles, high, native_triangles.max()+1)
    high, graph, _ = compile_constraints(source, zones, high)
    model = np.array([zone.get("effectiveModel", zone["model"]) for zone in zones["zones"]])
    skin_faces = model[graph["faceZone"]] == "skin"
    body_faces = np.isin(model[graph["faceZone"]], ["skin", "body-relative"])
    source_path = geometry / "reconstruction/normal-map-reference.npz"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(source_path, **high)
    features_for_binding = dict(skinFace=np.flatnonzero(skin_faces).tolist(),
                                bodyRelativeFace=np.flatnonzero(
                                    np.isin(model[graph["faceZone"]], ["body-relative", "articulated-shell"])
                                ).tolist(), inputHashes={str(source_path): digest(source_path)})
    with np.load(config["bodyAtlas"]) as atlas:
        binding, report = bind(high, features_for_binding, atlas,
                               config.get("skinUvConvention", "ffxiv-mirrored-skin"))

    material_roles = features["materialRoles"]
    authored = np.array([material_roles[str(int(material))]["role"] != "skin"
                         for material in high["sourceMaterial"][parents]])
    mesh = {**high, "position": candidate["position"], "uv": binding["uv"],
            "normal": corner_normals(high, candidate["position"], authored)}
    (geometry / "bindings").mkdir(exist_ok=True)
    np.savez_compressed(geometry / "bindings/bindings.npz", **binding)
    (geometry / "refit").mkdir(exist_ok=True)
    np.savez_compressed(geometry / "refit/attachments.npz", contactFixedVertex=binding["uvBackedVertex"])
    final_mesh = geometry / "fitted-v4.npz"
    np.savez_compressed(final_mesh, **mesh)
    (geometry / "zone-native-policy.json").write_text(json.dumps(dict(bodyFace=body_faces.tolist())))
    (geometry / "analysis.json").write_text(json.dumps(features))
    (geometry / "run.json").write_text(json.dumps(dict(finalMesh=str(final_mesh.resolve()))))
    np.savez_compressed(case / "native-mesh.npz", **preserve_mesh(high, mesh))
    descriptor = {**config, "nativeMeshMode": "preserve-v4"}
    (case / "config.json").write_text(json.dumps(descriptor))
    return report
