"""2B retry: preserve native shape controls and transport explicit body offsets."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from reference_surface import weld,patches,evaluate,unit,areas,write_obj
from clean_reference import normals
from reconstruct_normal_map import run as reconstruct
from reconstruct_gear_normals import GearNormalField
from refit_two_b_trial import operator
from compare_vanilla_bibo_uv import unfold
from compare_af_bases import closest_surface
import build_hybrid_uv_map as h

OUT=Path('outputs/two-b-offset-refit-v2')
OLD=Path('outputs/two-b-refit-v1')
SNAPSHOT=Path('../.work/resolver-representation-20261118/assets/c0201e0649_dwn.json')

def reconstruct_preserved():
    folder=OUT/'reconstruction';folder.mkdir(parents=True,exist_ok=True);source=dict(np.load(OLD/'reconstruction/source-reference.npz'));control=np.load(OLD/'reconstruction/control.npz');v,t=weld(source['sourcePosition']);pn,_=patches(source['sourcePosition'],source['sourceNormal'],t)
    samples=evaluate(pn,np.repeat(control['sourceFace'],3),control['sourceBarycentric'].reshape(-1,3));vertex=control['triangles'].ravel();_,first=np.unique(vertex,return_index=True);baseline=samples[first];assert len(baseline)==len(control['position'])
    # Native points are true shape controls, not free normal-fit variables.
    baseline[:len(v)]=v
    # Preserve material-contact curves and the native curved skin profiles
    # around the stocking compression zone, not merely their endpoints.
    incidence={}
    for face,tri in enumerate(t):
        for i,j in [(0,1),(1,2),(2,0)]:incidence.setdefault(tuple(sorted(tri[[i,j]])),[]).append(face)
    protected=set()
    for edge,hits in incidence.items():
        mids=source['sourceMaterial'][hits];y=v[list(edge),1].mean()
        if len(set(mids.tolist()))>1 or (0 in mids and 805<y<880):protected.add(edge)
    fixed_profile=set(range(len(v)));parent=control['sourceFace'];bc=control['sourceBarycentric'];ct=control['triangles']
    for face in range(len(ct)):
        for corner in range(3):
            for zero in np.flatnonzero(abs(bc[face,corner])<1e-12):
                edge=tuple(sorted(t[parent[face],[(zero+1)%3,(zero+2)%3]]))
                if edge in protected:fixed_profile.add(int(ct[face,corner]))
    fixed_profile=np.array(sorted(fixed_profile))
    np.savez_compressed(folder/'control.npz',position=baseline,triangles=control['triangles'],sourceFace=control['sourceFace'],sourceBarycentric=control['sourceBarycentric'])
    np.savez_compressed(folder/'source-reference.npz',**source)
    field=GearNormalField(source,SNAPSHOT,OLD/'assets')
    args=SimpleNamespace(reference=folder/'source-reference.npz',assets=OLD/'assets',output=folder,control=folder/'control.npz',position_weight=.0001,fixed_vertices=fixed_profile)
    reconstruct(args,field)
    d=dict(np.load(folder/'normal-map-reference.npz'));d['nativeFlatControlPosition']=control['position'];d['authoredCurveBaseline']=baseline;d['fixedNativeVertex']=np.arange(len(v));d['fixedProfileVertex']=fixed_profile;np.savez_compressed(folder/'normal-map-reference.npz',**d)
    assert np.array_equal(d['position'][:len(v)],v)
    assert np.array_equal(d['position'][fixed_profile],baseline[fixed_profile])
    return d

def rotate_offsets(offset,source_normal,target_normal):
    # Minimal normal-frame rotation: orthonormal, so both full distance and
    # signed normal offset survive. No rescaling or snapping of gear skin.
    a=unit(source_normal);b=unit(target_normal);axis=np.cross(a,b);cos=np.sum(a*b,axis=1);den=1+cos
    result=offset+np.cross(axis,offset)+np.cross(axis,np.cross(axis,offset))/np.maximum(den[:,None],1e-12)
    for i in np.flatnonzero(den<1e-8):
        tangent=np.cross(a[i],np.eye(3)[np.argmin(abs(a[i]))]);tangent/=np.linalg.norm(tangent);result[i]=2*np.dot(offset[i],tangent)*tangent-offset[i]
    return result

def run():
    OUT.mkdir(parents=True,exist_ok=True);paths=[h.AF,h.VF,Path('outputs/fixed-corner-wrap-v1/mapping.npz'),OLD/'geometry-filtered.npz',OLD/'reconstruction/source-reference.npz',OLD/'reconstruction/control.npz'];hashes={str(p):h.sha(p)for p in paths}
    g=reconstruct_preserved();source=np.load(OLD/'reconstruction/source-reference.npz');af=np.load(h.AF);vf=np.load(h.VF);body=np.load('outputs/fixed-corner-wrap-v1/mapping.npz');p=g['position'];t=g['triangles'];bv=body['mappedPosition'];bt=body['triangles'];leg_faces=np.flatnonzero(af['group']=='legs');vp=vf['position'];vt=vf['triangles'];vn=normals(vp,vt)
    target_controls,_=patches(af['position'][bt],af['normal'],bt)
    flat,vu,valid=h.native_material_surface(vf);native_faces=np.flatnonzero(valid&(vf['originalWorkingFace']>=0)&(vf['group']=='legs_skin'))
    # Start with an explicitly estimated geometric attachment everywhere.
    source_anchor,vanilla_face,vanilla_bary,_=h.bind(p,vp,vt,vf['group'],np.full(len(p),'legs'));_,bf,bb=closest_surface(source_anchor,bv[bt[leg_faces]]);body_face=leg_faces[bf];body_bary=bb
    target_anchor,target_n=evaluate(target_controls,body_face,body_bary,True);source_n=unit(np.einsum('ni,nij->nj',vanilla_bary,vn[vt[vanilla_face]]))
    skinface=g['group']=='legs_skin';corner_vertex=t[skinface].ravel();native_uv=unfold(source['sourceUv'],source['sourcePosition']);q=np.einsum('fci,fij->fcj',g['sourceBarycentric'][skinface],native_uv[g['sourceFace'][skinface]]).reshape(-1,2)
    sf,sb=h.addresses(vu[native_faces],q);tf,tb=h.addresses(body['alignedUv'][leg_faces],q);uv_known=(sf>=0)&(tf>=0)
    source_corner=np.full((len(q),3),np.nan);target_corner=source_corner.copy();sn=source_corner.copy();tn=source_corner.copy();known=np.flatnonzero(uv_known)
    source_corner[known]=np.einsum('ni,nij->nj',sb[known],vp[vt[native_faces[sf[known]]]])
    sn[known]=unit(np.einsum('ni,nij->nj',sb[known],vn[vt[native_faces[sf[known]]]]))
    target_corner[known],tn[known]=evaluate(target_controls,leg_faces[tf[known]],tb[known],True)
    fixed=np.zeros(len(p),bool);conflicts=[];uv_spread=[];selected_corner=np.full(len(p),-1,int)
    for vertex in np.unique(corner_vertex[uv_known]):
        hits=np.flatnonzero((corner_vertex==vertex)&uv_known);spread=max(np.linalg.norm(source_corner[hits]-source_corner[hits[0]],axis=1).max(),np.linalg.norm(target_corner[hits]-target_corner[hits[0]],axis=1).max());uv_spread.append(float(spread))
        if spread>1e-3:conflicts.append(int(vertex));continue
        k=hits[0];fixed[vertex]=True;selected_corner[vertex]=k;source_anchor[vertex]=source_corner[k];source_n[vertex]=sn[k];target_anchor[vertex]=target_corner[k];target_n[vertex]=tn[k];vanilla_face[vertex]=native_faces[sf[k]];vanilla_bary[vertex]=sb[k];body_face[vertex]=leg_faces[tf[k]];body_bary[vertex]=tb[k]
    offset=p-source_anchor;transported=rotate_offsets(offset,source_n,target_n);exact=target_anchor+transported
    # Filter only the estimated attachment deformation; exact UV attachment
    # points and their transported offsets are Dirichlet constraints.
    gl,gm=operator(p,t);free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed);system=diags(gm)+18.**2*gl;displacement=target_anchor-source_anchor;smoothed=displacement.copy()
    smoothed[free]=spsolve(system[free][:,free].tocsc(),gm[free,None]*displacement[free]-system[free][:,pins]@displacement[pins]);effective_target=source_anchor+smoothed;effective_target[fixed]=target_anchor[fixed];result=effective_target+transported;result[fixed]=exact[fixed]
    final_offset=result[fixed]-target_anchor[fixed];assert np.array_equal(result[fixed],exact[fixed]);assert np.linalg.norm(final_offset,axis=1).shape==np.linalg.norm(offset[fixed],axis=1).shape
    uv=g['uv'].copy();skinuv=uv[skinface].reshape(-1,2).copy();has_target=tf>=0;skinuv[has_target]=np.einsum('ni,nij->nj',tb[has_target],af['uv'][leg_faces[tf[has_target]]]);uv[skinface]=skinuv.reshape(-1,3,2)
    np.savez_compressed(OUT/'offset-refit.npz',position=result,triangles=t,uv=uv,originalUv=g['uv'],weights=g['weights'],boneNames=g['boneNames'],group=g['group'],sourceFace=g['sourceFace'],sourceBarycentric=g['sourceBarycentric'])
    np.savez_compressed(OUT/'attachments.npz',sourceAnchor=source_anchor,targetAnchor=target_anchor,effectiveTargetAnchor=effective_target,sourceNormal=source_n,targetNormal=target_n,sourceOffset=offset,transportedOffset=transported,unfilteredPosition=exact,uvBackedVertex=fixed,selectedSkinCorner=selected_corner,vanillaFace=vanilla_face,vanillaBary=vanilla_bary,afFace=body_face,afBary=body_bary,uvConflictVertices=np.array(conflicts),skinCornerHasUvReference=uv_known,skinCornerSourceAnchor=source_corner,skinCornerTargetAnchor=target_corner)
    write_obj(OUT/'2B-AF-offset-refit.obj',result,t,normals(result,t)[t],uv,g['group'])
    report=dict(status='Offset-preserving static trial; UV-backed attachments fixed',inputHashes=hashes,vertices=len(p),triangles=len(t),fixedNativeReconstructionVertices=len(g['fixedNativeVertex']),fixedUvAttachmentVertices=int(fixed.sum()),conflictingUvVerticesUsingLocalEstimate=conflicts,uvAliasAnchorSpreadBeforeFallbackMm=h.stats(uv_spread),fixedUvFinalPositionErrorMm=h.stats(np.linalg.norm(result[fixed]-exact[fixed],axis=1)),fixedUvDistancePreservationErrorMm=h.stats(abs(np.linalg.norm(final_offset,axis=1)-np.linalg.norm(offset[fixed],axis=1))),fixedUvSignedNormalOffsetErrorMm=h.stats(abs(np.sum(final_offset*target_n[fixed],axis=1)-np.sum(offset[fixed]*source_n[fixed],axis=1))),skinProjectionOntoAf=False,postTransferRimProjection=False,skinUvStatus='Provisional AF skin UV corner samples; production seam validation remains')
    report['fixedReconstructionProfileVertices']=len(g['fixedProfileVertex'])
    report['allVertexOffsetDistancePreservationErrorMm']=h.stats(abs(np.linalg.norm(result-effective_target,axis=1)-np.linalg.norm(offset,axis=1)))
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');assert all(h.sha(path)==value for path,value in hashes.items());print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
