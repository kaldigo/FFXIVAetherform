"""Testing runtime adapter: source zones -> neutral 1x -> native export contract.

Uses the selected-body atlas and the existing lineage-preserving native writer,
including its alternate-shape deformation and movement conversion.
"""
import json,time
from pathlib import Path
import numpy as np


def run(config,case):
    from runtime_solver import configure
    configure(config,case)
    from zone_surfaces import read_source
    from garment_zones import analyze,read_body_map
    from zone_refit import prepare_source,refit,load_graph
    from native_lineage import face_domains,preserve_mesh
    from reference_surface import load_snapshot
    case=Path(case);start=time.perf_counter();geometry=case/'geometry'
    source=read_source(config['snapshot']);zones,_=analyze(source,read_body_map(config['zoneBodyReference']))
    body=np.load(config['bodyAtlas']);interfaces=body['sourceInterfaceEdges'] if 'sourceInterfaceEdges' in body else None
    prepare_source(config['snapshot'],config['assets'],config['densityReference'],zones,geometry,
                   factor=1.,groups=config.get('densityGroups'),source_interfaces=interfaces)
    result=refit(geometry,config['bodyAtlas'],case/'zones',config.get('skinUvConvention','ffxiv-mirrored-skin'))
    # Static acceptance is authoritative. An unsupported fit must never be
    # emitted as a successful analyzed model; the plugin retains its fallback.
    if not result['geometryAcceptance']:
        raise ValueError('Zone fit declined: '+', '.join(result['declineReasons']))
    return finalize(config,case,result,start)


def finalize(config,case,result,start=None):
    """Emit only an already accepted fit, including a retained full-fit checkpoint."""
    from reference_surface import load_snapshot
    from native_lineage import face_domains,preserve_mesh
    from zone_refit import load_graph
    if not result.get('geometryAcceptance',False):raise ValueError('Cannot finalize a declined geometry fit')
    if start is None:start=time.perf_counter()
    case=Path(case);geometry=case/'geometry'
    zones=json.loads((geometry/'zones.json').read_text())
    snapshot,_,meshes=load_snapshot(config['snapshot'])
    high=dict(np.load(geometry/'source.npz'));high.update(face_domains(snapshot,meshes))
    np.savez_compressed(geometry/'reconstruction/normal-map-reference.npz',**high)
    mesh=dict(np.load(case/'zones/zone-candidate/mesh.npz'))
    analysis=json.loads((geometry/'geometry-features.json').read_text())
    graph=load_graph(geometry);face_body=np.array([
        zones['zones'][int(z)].get('effectiveModel',zones['zones'][int(z)]['model']) in ('skin','body-relative')
        for z in graph['faceZone']],bool)
    # Preserve the published native movement-role policy.
    (geometry/'zone-native-policy.json').write_text(json.dumps(dict(bodyFace=face_body.tolist())))
    (geometry/'analysis.json').write_text(json.dumps(analysis))
    binding=dict(np.load(case/'zones/bindings.npz'))
    (geometry/'bindings').mkdir();np.savez_compressed(geometry/'bindings/bindings.npz',**binding)
    (geometry/'refit').mkdir();attachments=dict(contactFixedVertex=binding['uvBackedVertex'])
    np.savez_compressed(geometry/'refit/attachments.npz',**attachments)
    from garment_shading import corner_normals
    authored_faces=np.array([analysis['materialRoles'][str(int(x))]['role']!='skin' for x in high['sourceMaterial'][high['sourceFace']]])
    from static_layer_clearance import apply as local_layer_clearance
    mesh,local_audit=local_layer_clearance(high,mesh,binding,zones['zones'],graph,body_atlas=config['bodyAtlas'])
    result['staticExteriorLayerCorrection']=local_audit
    (case/'static-layer-correction.json').write_text(json.dumps(local_audit,indent=2))
    mesh['normal']=corner_normals(high,mesh['position'],authored_faces)
    if local_audit['applied']:
        np.savez_compressed(case/'zones/zone-candidate/mesh.npz',**mesh)
    low=preserve_mesh(high,mesh)
    np.savez_compressed(case/'native-mesh.npz',**low)
    (geometry/'run.json').write_text(json.dumps(dict(finalMesh=str((case/'zones/zone-candidate/mesh.npz').resolve()))))
    (case/'result.json').write_text(json.dumps(dict(status='zone-runtime-candidate',analysis='source-zones',
        density=1,geometryAcceptance=True,simplificationSkipped=True,finalMeshMethod='lossless-native-lineage',
        triangles=len(mesh['triangles']),seconds=time.perf_counter()-start)))
    return result
