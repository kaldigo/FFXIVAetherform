"""Restore exact native corner bindings; never optimize flat face interiors."""
import json
from pathlib import Path
import numpy as np
import build_hybrid_uv_map as h
from refine_hybrid_uv_map import centre_trace,defects,untangle_local
from reference_surface import write_obj

OUT=Path('outputs/hybrid-corner-map-v3')
SOURCE=Path('outputs/hybrid-uv-map-v2/mapping.npz')
AUDIT=Path('outputs/hybrid-corner-audit-v1/corner-bindings.npz')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    m=np.load(SOURCE);a=np.load(AUDIT);af=np.load(h.AF);vf=np.load(h.VF)
    protected=[SOURCE,AUDIT,h.AF,h.VF]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'))
    hashes={str(path):h.sha(path) for path in protected}
    p=m['mappedPosition'].copy();t=m['triangles'];bound=a['vertexHasConsistentNativeBinding'];conflict=a['vertexHasConflictingNativeBinding']
    before=p.copy();p[bound]=a['proposedPosition'][bound]
    face=m['vanillaFace'].copy();bary=m['vanillaBary'].copy();face[bound]=a['proposedVanillaFace'][bound];bary[bound]=a['proposedVanillaBary'][bound]
    slots=np.full(len(p),'legs',dtype='<U4');slots[np.unique(t[af['group']=='top'])]='top'
    scale=json.loads(Path('outputs/hybrid-uv-map-v2/report.json').read_text())['centre']['scale']
    p,repairs=untangle_local(p,m['afPosition'],t,vf,slots,bound,m['centreConstrainedVertex'],scale)
    # Geometric repairs may only move unbound estimates/conflicts. Exact
    # available native corner bindings remain the hard constraint.
    assert np.array_equal(p[bound],a['proposedPosition'][bound])
    moved_unbound=(~bound)&(np.linalg.norm(p-before,axis=1)>1e-10)
    if moved_unbound.any():p[moved_unbound],face[moved_unbound],bary[moved_unbound],_=h.bind(p[moved_unbound],vf['position'],vf['triangles'],vf['group'],slots[moved_unbound])
    expected=a['cornerTargetPosition'];found=a['cornerHasNativeReference'];error=np.linalg.norm(p[t]-expected,axis=2)
    exact=found&bound[t]
    replay=np.einsum('ni,nij->nj',bary,vf['position'][vf['triangles'][face]])
    assert np.max(np.linalg.norm(replay-p,axis=1))<1e-8
    assert np.max(error[exact])<=1e-4+1e-9
    _,trace,_,_=centre_trace(m['afPosition'],t,p,m['mode'])
    assert np.max(abs(trace[:,0]))<1e-8
    bad=defects(p,t,vf,af['group'])
    changed=np.linalg.norm(p-before,axis=1)>1e-4
    report=dict(role='Corner-first correspondence candidate; no triangle-centre fit objective',status='Review candidate; accepted fitting meshes and wrap handoff unchanged',inputHashes=hashes,
        corners=int(t.size),nativeReferencedCorners=int(found.sum()),lockedConsistentNativeVertices=int(bound.sum()),lockedNativeCorners=int(exact.sum()),
        lockedNativeCornerErrorMm=h.stats(error[exact]),restoredVerticesOver0_0001mm=int(changed.sum()),restoredVertexDisplacementMm=h.stats(np.linalg.norm(p[changed]-before[changed],axis=1)),
        conflictingNativeVertices=int(conflict.sum()),conflictingCornerTargetSpreadMm=h.stats(a['vertexReferenceSpreadMm'][conflict]),
        cornersWithoutNativeReference=int((~found).sum()),allVertexSurfaceReplayMm=h.stats(np.linalg.norm(replay-p,axis=1)),protectedCrotchCentreTraceMm=h.stats(abs(trace[:,0])),
        unboundOrientationRepairs=repairs,orientationScreenFlags=np.flatnonzero(bad).tolist(),orientationScreenFlagCount=int(bad.sum()),
        decision='Preserve every consistent available native corner binding. Never free a corner merely because its vertex has multiple UV coordinates. Conflicts require different target XYZs at one shared vertex and remain explicitly unresolved. Donor-guided and missing areas retain the prior local estimate for now. Surface distance and flat triangle interpolation are separate diagnostics, not corner-match errors.')
    np.savez_compressed(OUT/'mapping.npz',**{k:m[k] for k in m.files if k not in ['mappedPosition','vanillaFace','vanillaBary']},mappedPosition=p,vanillaFace=face,vanillaBary=bary,
        lockedNativeCornerVertex=bound,nativeCornerConflictVertex=conflict,cornerHasNativeReference=found,cornerTargetPosition=expected,cornerErrorMm=error)
    write_obj(OUT/'AF-on-Vanilla-corner-first.obj',p,t,h.safe_normals(p,t)[t],af['uv'],af['group'])
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(h.sha(path)==value for path,value in hashes.items())
    print(json.dumps({k:v for k,v in report.items() if k not in ['inputHashes','decision']},indent=2),flush=True)

if __name__=='__main__':run()
