"""Testing runtime adapter: source zones -> neutral 1x -> native export contract.

Uses the selected-body atlas and the existing lineage-preserving native writer,
including its alternate-shape deformation and movement conversion.
"""
import json,time
from pathlib import Path
import numpy as np


def run(config,case):
    from zone_surfaces import read_source
    from garment_zones import analyze,read_body_map
    from zone_refit import prepare_source,refit,load_graph
    from native_lineage import face_domains
    from reference_surface import load_snapshot
    from garment_simplification import simplify,geometry_audit,refinement_locks,require_reduction_quality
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
    snapshot,_,meshes=load_snapshot(config['snapshot'])
    high=dict(np.load(geometry/'source.npz'));high.update(face_domains(snapshot,meshes))
    np.savez_compressed(geometry/'reconstruction/normal-map-reference.npz',**high)
    mesh=dict(np.load(case/'zones/zone-candidate/mesh.npz'))
    analysis=json.loads((geometry/'geometry-features.json').read_text())
    graph=load_graph(geometry);face_body=np.array([
        zones['zones'][int(z)].get('effectiveModel',zones['zones'][int(z)]['model']) in ('skin','body-relative')
        for z in graph['faceZone']],bool)
    # Native writer needs exact native lineage, not old per-polygon labels.
    (geometry/'zone-native-policy.json').write_text(json.dumps(dict(bodyFace=face_body.tolist())))
    (geometry/'analysis.json').write_text(json.dumps(analysis))
    binding=dict(np.load(case/'zones/bindings.npz'))
    (geometry/'bindings').mkdir();np.savez_compressed(geometry/'bindings/bindings.npz',**binding)
    (geometry/'refit').mkdir();attachments=dict(contactFixedVertex=binding['uvBackedVertex'])
    np.savez_compressed(geometry/'refit/attachments.npz',**attachments)
    af=np.load(config['finalDensityReference']);extra=np.array([],int);history=[]
    reduction=case/'reduction';reduction.mkdir()
    for attempt in range(10):
        low,report=simplify(high,mesh,af,config.get('densityGroups'),reduction/('pass-'+str(attempt)),attachments,analysis=analysis,extra_locked=extra)
        audit=geometry_audit(high,mesh,low);updated=refinement_locks(high,mesh,low,audit,report,extra)
        history.append(dict(reduction=report,audit=audit))
        if np.array_equal(extra,updated):break
        extra=updated
    require_reduction_quality(audit,report)
    np.savez_compressed(reduction/'mesh.npz',**low)
    (geometry/'run.json').write_text(json.dumps(dict(finalMesh=str((case/'zones/zone-candidate/mesh.npz').resolve()))))
    (case/'result.json').write_text(json.dumps(dict(status='zone-runtime-candidate',analysis='source-zones',
        density=1,geometryAcceptance=True,reductionHistory=history,seconds=time.perf_counter()-start)))
    return result
