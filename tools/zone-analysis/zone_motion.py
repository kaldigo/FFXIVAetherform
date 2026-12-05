"""Controlled authored-weight pose probes of zone fits, not physics certification."""
import json
from pathlib import Path
import numpy as np
from body_motion import load_rig,vertex_weights,deformation_metrics,CASES
from zone_solve import solve,polar
from garment_pipeline import export
from clean_reference import normals


def probe(prepared,folder,rig_path,graph,zones):
    folder=Path(folder);mesh=dict(np.load(folder/'zone-candidate/mesh.npz'));binding=np.load(folder/'bindings.npz');p=mesh['position'];t=mesh['triangles']
    result=dict(status='diagnostic-only',weightConversionImplemented=False,physicsSimulation=False,poses=[])
    try:
        rig=load_rig(rig_path);w=vertex_weights(mesh)
        missing=set(map(str,mesh['boneNames']))-set(rig.names)
        if missing:raise ValueError('Missing authored rig channels: '+', '.join(sorted(missing)))
        for case in CASES:
            if case['id'] not in ('arms_raise','forward_reach','wide_step','sit'):continue
            initial,linear=rig.skin(p,w,mesh['boneNames'],rig.world(case,.5))
            q,report=solve(p,t,initial,polar(linear),binding['uvBackedVertex'],zones,graph)
            before=deformation_metrics(p,initial,t,linear);after=deformation_metrics(p,q,t,linear)
            rec=dict(pose=case['id'],authoredReversedFaces=int((before['signedArea']<=0).sum()),zoneTargetReversedFaces=int((after['signedArea']<=0).sum()),maximumProtectedErrorMm=report['maximumProtectedErrorMm'],maximumSupportCorrectionMm=float(np.linalg.norm(q-initial,axis=1).max(initial=0)))
            result['poses'].append(rec)
            export(folder/'pose-probes'/case['id'],{**mesh,'position':q,'normal':normals(q,t)[t]})
    except Exception as error:result.update(status='declined',reason=str(error),errorType=type(error).__name__)
    result['limitations']=['Authored-weight pose targets only; these targets are not converted native weights.','No posed collision acceptance, Havok or PHYB validation.','A static candidate remains declined when any static gate fails.']
    (folder/'pose-probes.json').write_text(json.dumps(result,indent=2)+'\n');return result
