"""Rebuild corner bindings after UV boundary registration; exact pins stay fixed."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import build_hybrid_uv_map as h
import refine_hybrid_uv_map as r
from clean_reference import graph
from reference_surface import write_obj

OUT=Path('outputs/aligned-corner-map-v4')
SOURCE=Path('outputs/hybrid-corner-map-v3/mapping.npz')
AUDIT=Path('outputs/aligned-corner-audit-v1/corner-bindings.npz')
ALIGN=Path('outputs/uv-boundary-alignment-v1/aligned-uv.npz')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    af=np.load(h.AF);vf=np.load(h.VF);m=np.load(SOURCE);a=np.load(AUDIT);alignment=np.load(ALIGN)
    paths=[h.AF,h.VF,SOURCE,AUDIT,ALIGN,Path('outputs/uv-boundary-alignment-v1/registered-donors.npz')]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'))
    hashes={str(p):h.sha(p)for p in paths}
    v=af['position'];t=af['triangles'];uv=alignment['alignedUv'];p=m['mappedPosition'].copy();previous=p.copy();vp=vf['position'];vt=vf['triangles']
    native=a['vertexHasConsistentNativeBinding'];assert not a['vertexHasConflictingNativeBinding'].any()
    p[native]=a['proposedPosition'][native]
    slots=np.full(len(v),'legs',dtype='<U4');slots[np.unique(t[af['group']=='top'])]='top'
    flat,_,_=h.native_material_surface(vf);data=np.load('outputs/uv-boundary-alignment-v1/registered-donors.npz')
    corner_vertex=t.ravel();corner_slot=np.repeat(af['group'],3);corner_uv=uv.reshape(-1,2)
    donor_position=np.full((len(corner_vertex),3),np.nan);donor_owner=np.full(len(corner_vertex),-1,int);donor_reports={}
    for source,key in enumerate(r.KEYS):
        if source<2:continue
        slot='legs' if 'legs' in key else 'top'
        corrected=data[key+'_p']
        ids=np.flatnonzero((~native[corner_vertex])&(corner_slot==slot)&(donor_owner<0))
        if not len(ids):continue
        q,found=h.locate(data[key+'_uv'],corner_uv[ids],corrected)
        selected=ids[found]
        donor_position[selected],_,_,_=h.bind(q[found],vp,vt,vf['group'],np.full(len(selected),slot),flat)
        donor_owner[selected]=source;donor_reports[key]=dict(cornerSamples=len(selected),registration='UV-aligned, physically welded donor displacement field')
    # A donor is a guide for skin absent from vanilla's own UV chart. Keep it
    # distinct from a direct native binding, inspect every available corner,
    # and never average differing 3D seam targets to declare an exact match.
    donor_vertex=np.zeros(len(v),bool);donor_spread=np.full(len(v),np.nan);owner=np.full(len(v),-1,int)
    indices=np.flatnonzero(donor_owner>=0);order=indices[np.argsort(corner_vertex[indices],kind='stable')]
    count=np.bincount(corner_vertex[indices],minlength=len(v));ends=np.cumsum(count);starts=np.r_[0,ends[:-1]]
    for vertex in np.flatnonzero(count):
        ii=order[starts[vertex]:ends[vertex]];q=donor_position[ii]
        spread=float(np.linalg.norm(q[:,None]-q[None,:],axis=2).max());donor_spread[vertex]=spread
        if spread<=.05:
            pick=ii[np.argmin(donor_owner[ii])];p[vertex]=donor_position[pick];owner[vertex]=donor_owner[pick];donor_vertex[vertex]=True
    fixed=native|donor_vertex;missing=np.flatnonzero(~fixed);known=np.flatnonzero(fixed)
    avg,_=graph(v,t);L=diags(np.ones(len(v)))-avg;delta=np.zeros_like(v);delta[known]=p[known]-previous[known]
    delta[missing]=spsolve(L[missing][:,missing].tocsc(),-L[missing][:,known]@delta[known]);p[missing]=previous[missing]+delta[missing]
    # Continue the existing local grid from new native/donor boundaries. This
    # is not a triangle-centre optimization and cannot move the native pins.
    locked=native|donor_vertex
    donor_target=p[donor_vertex].copy()
    estimate=~locked;estimated=np.flatnonzero(estimate);centre=m['centreConstrainedVertex']
    meaningful=centre[native[centre]&(abs(v[centre,0])>1)]
    scale=float(np.median(p[meaningful,0]/v[meaningful,0]))
    native_target=p[native].copy()
    lower=np.union1d(np.flatnonzero(estimate&(slots=='legs')),centre);upper=np.flatnonzero(estimate&(slots=='top'))
    for _ in range(6):
        mirror=v[estimated]*[-1,1,1];_,mf,mb,_=h.bind(mirror,v,t,af['group'],slots[estimated])
        counterpart=np.einsum('ni,nij->nj',mb,p[t[mf]])*[-1,1,1]
        p[estimated]=.5*(p[estimated]+counterpart)
        p[centre,0]=scale*v[centre,0]
        p[lower],_,_=r.plane_bind(p[lower],vp,vt,vf['group'])
        if len(upper):p[upper],_,_,_=h.bind(p[upper],vp,vt,vf['group'],slots[upper])
    # One native centre-rim point has ~0.00005 mm source asymmetry. Its exact
    # plane binding differs by less than the declared 0.0001 mm corner tolerance.
    normalised_native=p[native].copy();assert np.linalg.norm(normalised_native-native_target,axis=1).max()<1e-4
    p,quality=r.repair_free_joins(p,v,t,vf,slots,locked,estimate,centre,scale,avg,mf,mb)
    p,repairs=r.untangle_local(p,v,t,vf,slots,locked,centre,scale)
    assert np.array_equal(p[native],normalised_native)
    assert np.array_equal(p[donor_vertex],donor_target)
    face=m['vanillaFace'].copy();bary=m['vanillaBary'].copy()
    p,face,bary,_=h.bind(p,vp,vt,vf['group'],slots)
    target=a['cornerTargetPosition'];found=a['cornerHasNativeReference'];error=np.linalg.norm(p[t]-target,axis=2)
    assert np.max(error[found])<1e-4
    _,trace,_,_=r.centre_trace(v,t,p,m['mode']);assert abs(trace[:,0]).max()<1e-8
    bad=r.defects(p,t,vf,af['group']);mode=np.where(locked,0,np.where((abs(v[:,0])<65)&(v[:,1]>800)&(v[:,1]<955),2,1))
    donor_corner_reference=(donor_owner>=0)&donor_vertex[corner_vertex]
    donor_corner_error=np.linalg.norm(p[corner_vertex[donor_corner_reference]]-donor_position[donor_corner_reference],axis=1)
    report=dict(role='UV boundary-aligned, corner-first mapping',status='Separate review candidate; accepted meshes and wrap handoff unchanged',inputHashes=hashes,
        afVertices=len(v),afFaceCorners=int(t.size),nativeReferencedCorners=int(found.sum()),nativeBoundVertices=int(native.sum()),conflictingNativeVertices=int(a['vertexHasConflictingNativeBinding'].sum()),
        nativeCornerErrorMm=h.stats(error[found]),nativeSharedVertexTargetSpreadMm=h.stats(a['vertexReferenceSpreadMm'][native]),
        donorGuideVertices=int(donor_vertex.sum()),lockedUvGuidedVertices=int(locked.sum()),donorCornerSamples=int((donor_owner>=0).sum()),donorCornerBindingErrorMm=h.stats(donor_corner_error),donorGuideSources=donor_reports,donorSharedVertexTargetSpreadMm=h.stats(donor_spread[np.isfinite(donor_spread)]),
        donorGuidedVerticesWithInconsistentCornerTargets=int((np.isfinite(donor_spread)&(donor_spread>.05)).sum()),remainingEstimatedVertices=int(estimate.sum()),
        nativeCentrePrecisionAdjustmentMm=h.stats(np.linalg.norm(normalised_native-native_target,axis=1)),protectedCrotchCentreTraceMm=h.stats(abs(trace[:,0])),
        freeJoinRepair=quality,localUnboundRepairs=repairs,orientationScreenFlags=np.flatnonzero(bad).tolist(),orientationScreenFlagCount=int(bad.sum()),
        scope='Native UV-bound corners are evaluated against the corrected cross-layout UV coordinates. Donor-only and local-grid regions remain estimates, not exact native UV matches. Original AF model UVs and topology are unchanged. No flat-face-centre objective.')
    replay=np.einsum('ni,nij->nj',bary,vp[vt[face]]);report['vertexSurfaceReplayMm']=h.stats(np.linalg.norm(replay-p,axis=1));assert np.linalg.norm(replay-p,axis=1).max()<1e-8
    route=np.full(len(v),-1,int);route[native]=(slots[native]=='legs').astype(int);route[donor_vertex]=owner[donor_vertex]
    np.savez_compressed(OUT/'mapping.npz',**{k:m[k]for k in m.files if k not in ['mappedPosition','vanillaFace','vanillaBary','mode','donor','lockedNativeCornerVertex','nativeCornerConflictVertex','cornerHasNativeReference','cornerTargetPosition','cornerErrorMm']},
        mappedPosition=p,vanillaFace=face,vanillaBary=bary,mode=mode,donor=route,alignedUv=uv,lockedNativeCornerVertex=native,nativeCornerConflictVertex=a['vertexHasConflictingNativeBinding'],cornerHasNativeReference=found,cornerTargetPosition=target,cornerErrorMm=error,
        donorGuidedVertex=donor_vertex,lockedUvGuidedVertex=locked,donorCornerOwner=donor_owner.reshape(-1,3),donorCornerTargetPosition=donor_position.reshape(-1,3,3),donorVertexTargetSpreadMm=donor_spread)
    write_obj(OUT/'AF-on-Vanilla-aligned-corners.obj',p,t,h.safe_normals(p,t)[t],af['uv'],af['group'])
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');write_bindings_csv();assert all(h.sha(path)==value for path,value in hashes.items())
    print(json.dumps({k:report[k]for k in ['nativeReferencedCorners','nativeBoundVertices','conflictingNativeVertices','nativeCornerErrorMm','donorGuideVertices','donorGuidedVerticesWithInconsistentCornerTargets','protectedCrotchCentreTraceMm','orientationScreenFlagCount']},indent=2),flush=True)
    h.OUT=OUT;h.render(af,vf,p,previous,m['testGrid'],mode,previous_label='Before boundary alignment',current_label='Aligned corner mapping')

def write_bindings_csv():
    m=np.load(OUT/'mapping.npz');af=np.load(h.AF);t=m['triangles'];uv=m['alignedUv'];p=m['mappedPosition'];f=m['vanillaFace'];b=m['vanillaBary']
    native=m['cornerHasNativeReference'];native_vertex=m['lockedNativeCornerVertex'];nt=m['cornerTargetPosition'];guide=m['donorCornerOwner'];gt=m['donorCornerTargetPosition'];guide_vertex=m['donorGuidedVertex']
    with (OUT/'CornerBindings.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['AF_face','corner','AF_vertex','reference_type','reference_source','original_u','original_v','aligned_u','aligned_v','vanilla_face','bary_a','bary_b','bary_c','target_x_mm','target_y_mm','target_z_mm','binding_error_mm'])
        original=af['uv']
        for face in range(len(t)):
            for c in range(3):
                vertex=t[face,c]
                if native[face,c]:kind='native';source='stock';target=nt[face,c];error=float(np.linalg.norm(p[vertex]-target))
                elif guide[face,c]>=0 and guide_vertex[vertex]:kind='donor_proxy';source=r.KEYS[guide[face,c]];target=gt[face,c];error=float(np.linalg.norm(p[vertex]-target))
                elif native_vertex[vertex]:kind='shared_native_vertex';source='other_corner_same_vertex';target=p[vertex];error=''
                elif guide_vertex[vertex]:kind='shared_donor_vertex';source='other_corner_same_vertex';target=p[vertex];error=''
                else:kind='local_estimate';source='grid_continuation';target=p[vertex];error=''
                writer.writerow([face,c,int(vertex),kind,source,*original[face,c],*uv[face,c],int(f[vertex]),*b[vertex],*target,error])

if __name__=='__main__':run()
