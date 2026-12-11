"""Advance difficult layered fits from the source instead of untangling one jump."""
import time
import numpy as np
from zone_solve import solve,polar,DegenerateCarrierError
from zone_final_acceptance import source_orientation
from zone_layers import hard_controls
from zone_clothing_clearance import apply as clearance
from zone_stage_geometry import prepare as prepare_stage,StageGeometryError


def advance(mesh,initial,binding,zones,graph,cloth,shell_evidence,context):
    p,t=mesh['position'],mesh['triangles'];skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    exact=binding['uvBackedVertex'].copy();exact[np.unique(t[skin])]=True
    controls=hard_controls(t,graph['faceZone'],zones,binding['uvBackedVertex'])
    pairs,evidence,native_shells=shell_evidence;current=p.copy();previous_support=p.copy();alpha=0.;step=.25;history=[];last=None;start=time.perf_counter()
    for attempt in range(40):
        next_alpha=min(1.,alpha+step);rotation=polar((1-next_alpha)*np.eye(3)+next_alpha*binding['bodyRotation'])
        seed=p+next_alpha*(initial-p);stage_binding={**binding,'bodyRotation':rotation,'bodyMorphFraction':next_alpha}
        stage_failure=None;solved={}
        try:
            supported,solved=solve(p,t,seed,rotation,binding['uvBackedVertex'],zones,graph)
            candidate=current+supported-previous_support;candidate[exact]=seed[exact]
            if graph.get('sharedWaistSupportDriver') is not None:
                from zone_shared_support import apply as shared_support
                candidate,solved['sharedWaistSupport']=shared_support(mesh,candidate,stage_binding,zones,graph,driver=graph['sharedWaistSupportDriver'])
            candidate,reference,_,orientation_repair=prepare_stage(mesh,candidate,stage_binding,zones,graph,solved,pairs,controls=controls,exact=exact)
            candidate,audit=clearance(mesh,candidate,seed,stage_binding,zones,graph,cloth,solved['assemblyFrame'],source_reference_normals=reference,context=context,shell_evidence=shell_evidence)
            complete=audit['adopted'] and audit['remainingNovelSkinClothPairs']==0 and audit['remainingClothingPairs']==0
            orientation=source_orientation(mesh,candidate,stage_binding,zones,graph,solved['assemblyFrame'],solved['zones'])
            complete=complete and not orientation['opposedFaces'] and not orientation['collapsedFaces']
        except (StageGeometryError,DegenerateCarrierError) as error:
            complete=False;stage_failure=dict(kind=type(error).__name__,message=str(error),evidence=getattr(error,'audit',{}))
            audit=dict(remainingNovelSkinClothPairs=None,remainingClothingPairs=None)
            orientation=dict(opposedFaces=getattr(error,'audit',{}).get('opposedFaces',[]))
            orientation_repair=dict(stageRejected=True)
        history.append(dict(alpha=float(next_alpha),step=float(step),accepted=bool(complete),remainingSkinPairs=audit['remainingNovelSkinClothPairs'],remainingClothingPairs=audit['remainingClothingPairs'],orientationFailures=len(orientation['opposedFaces']),orientationRepair=orientation_repair))
        if stage_failure is not None:history[-1]['stageFailure']=stage_failure
        if 'sharedWaistSupport' in solved:history[-1]['sharedWaistSupport']=solved['sharedWaistSupport']
        print('layer continuation',history[-1],flush=True)
        if not complete:
            step*=.5
            if step<1/128:break
            continue
        current=candidate;previous_support=supported;alpha=next_alpha;last=(audit,solved)
        if alpha>=1-1e-12:return current,last[0],dict(accepted=True,steps=history,seconds=time.perf_counter()-start)
        step=min(.25,step*1.5)
    return None,None,dict(accepted=False,steps=history,reachedFraction=float(alpha),seconds=time.perf_counter()-start)
