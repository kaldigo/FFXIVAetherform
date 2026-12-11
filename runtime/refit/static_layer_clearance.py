"""Source-backed local exterior correction of an already accepted static fit."""
import numpy as np


def apply(high,mesh,binding,zones,graph,body_atlas):
    from local_layer_relationships import compile_layers
    from sheet_exposure import find
    from local_sheet_clearance import correct
    high=dict(high)
    if 'nativeFlatPosition' not in high:
        corners=np.einsum('fci,fij->fcj',high['sourceBarycentric'],high['sourcePosition'][high['sourceFace']])
        flat=np.zeros_like(high['position']);counts=np.bincount(high['triangles'].ravel(),minlength=len(flat))
        np.add.at(flat,high['triangles'].ravel(),corners.reshape(-1,3));flat/=np.maximum(counts,1)[:,None]
        if np.linalg.norm(flat[high['triangles']]-corners,axis=2).max(initial=0)>.001:
            raise ValueError('Original source corners have inconsistent native positions')
        high['nativeFlatPosition']=flat
    with np.load(body_atlas) as atlas:
        body=atlas['mappedPosition'][atlas['bodyTriangles']]
    plan=compile_layers(high,dict(zones=zones),graph,body)
    relationships=plan['relationships']
    q=mesh['position'];t=high['triangles'];fz=graph['faceZone']
    base=dict(applied=False,garmentSelectorsUsed=False,movementWeightsChanged=False,uvChanged=False)
    if not any(not r.get('kind') for r in relationships):
        return mesh,dict(base,reason='No source-proven close sheets')
    samples,before=find(high['nativeFlatPosition'][t],q[t],fz,zones,relationships)
    if not samples:return mesh,dict(base,reason='No exterior source-gap deficit',before=before)
    fixed=np.asarray(binding['uvBackedVertex'],bool).copy()
    skin=np.array([zones[int(z)].get('effectiveModel',zones[int(z)]['model'])=='skin' for z in fz])
    fixed[np.unique(t[skin])]=True
    fixed[np.asarray(binding['canonicalBodyCutVertex'],bool)]=True
    roots=np.unique([int(v) for values in graph.get('roots',{}).values() for v in values])
    fixed[roots.astype(int)]=True
    corrected,fields=correct(high,zones,fz,q,samples,fixed)
    np.testing.assert_array_equal(corrected[fixed],q[fixed])
    before_cross=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
    after_cross=np.cross(corrected[t[:,1]]-corrected[t[:,0]],corrected[t[:,2]]-corrected[t[:,0]])
    valid=np.linalg.norm(before_cross,axis=1)>1e-10
    if np.any(np.sum(before_cross[valid]*after_cross[valid],axis=1)<=0):
        raise ValueError('Local exterior correction changes face orientation')
    remaining,after=find(high['nativeFlatPosition'][t],corrected[t],fz,zones,relationships)
    if len(remaining)>len(samples):raise ValueError('Local exterior correction adds exposed contacts')
    result=dict(mesh,position=corrected)
    return result,dict(base,applied=True,before=before,after=after,fields=fields,
        changedVertices=int(np.count_nonzero(np.linalg.norm(corrected-q,axis=1)>1e-8)),
        maximumMovementMm=float(np.linalg.norm(corrected-q,axis=1).max(initial=0)),
        trustedAttachmentsSkinCutsAndSupportRootsExactlyRetained=True)
