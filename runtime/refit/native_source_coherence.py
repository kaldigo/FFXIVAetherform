"""Experimental minimal-displacement coherence for verified native cloth aliases."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import factorized
from supported_panel_guide import shell_operator
from clean_reference import normals

def cohere(mesh,analysis,radius=18.):
    p=mesh['position'];t=mesh['triangles'];count=len(p)
    raw_corner=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourcePosition'][mesh['sourceFace']])
    raw=np.zeros_like(p);mass_count=np.bincount(t.ravel(),minlength=count);np.add.at(raw,t.ravel(),raw_corner.reshape(-1,3));raw/=np.maximum(mass_count,1)[:,None]
    key=raw.round(3);ambiguous=np.zeros(count,bool);np.logical_or.at(ambiguous,t.ravel(),np.any(raw_corner.round(3)!=key[t],axis=2).ravel())
    corner=np.zeros(count,bool);np.logical_or.at(corner,t.ravel(),(mesh['sourceBarycentric'].max(2)>1-1e-10).ravel())
    ids=np.flatnonzero(corner&~ambiguous);_,inverse,sizes=np.unique(key[ids],axis=0,return_inverse=True,return_counts=True)
    first=np.full(count,len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3));first=np.minimum(first,len(t)-1)
    material=mesh['sourceMaterial'][mesh['sourceFace']];skin=np.array([analysis['materialRoles'][str(int(m))]['role']=='skin' for m in material]);skin_vertex=np.zeros(count,bool);skin_vertex[np.unique(t[skin])]=True
    n=normals(mesh.get('flatPosition',p),t);ci=np.argmax(t[first]==np.arange(count)[:,None],axis=1);w=mesh['weights'][first,ci]
    locked=np.zeros(count,bool);locked[skin_vertex]=True;locked[np.asarray(mesh.get('fixedProfileVertex',[]),int)]=True
    parent=np.arange(count);groups=[];skipped=0
    for group in np.flatnonzero(sizes>1):
        verts=ids[inverse==group]
        if skin_vertex[verts].any() or len(np.unique(material[first[verts]]))!=1:continue
        if np.max(np.abs(w[verts]-w[verts[0]]).sum(1))>1e-4:continue
        if not np.any(n[verts]@n[verts].T<-.98):continue
        pins=verts[locked[verts]]
        if len(pins)>1 and np.linalg.norm(p[pins]-p[pins[0]],axis=1).max()>1e-5:skipped+=1;continue
        parent[verts]=verts[0];groups.append(verts)
    report=dict(nativeAliasGroups=len(groups),nativeAliasVertices=sum(map(len,groups)),skippedConflictingProtectedGroups=skipped,radiusMm=radius,geometryWelded=False,uvOrWeightsChanged=False)
    if not groups:return dict(mesh),dict(report,adopted=True,maximumMovementMm=0.,remainingAliasGapMm=0.)
    representatives,index=np.unique(parent,return_inverse=True);P=coo_matrix((np.ones(count),(np.arange(count),index)),shape=(count,len(representatives))).tocsr()
    K,mass=shell_operator(p,t);Q=diags(np.maximum(mass,1e-6))+radius**2*K;H=(P.T@Q@P).tocsc();rhs=np.asarray(P.T@(Q@p))
    pinned=np.unique(index[locked]);free=np.setdiff1d(np.arange(len(representatives)),pinned);x=p[representatives].copy()
    for group in pinned:x[group]=p[np.flatnonzero(locked&(index==group))[0]]
    if len(free):x[free]=factorized(H[free][:,free].tocsc())(rhs[free]-H[free][:,pinned]@x[pinned])
    q=np.asarray(P@x);before=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);after=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]);valid=np.linalg.norm(before,axis=1)>1e-10
    reversed_=valid&(np.einsum('ij,ij->i',before,after)<=1e-6*np.einsum('ij,ij->i',before,before));ratio=np.linalg.norm(after[valid],axis=1)/np.linalg.norm(before[valid],axis=1)
    displacement=np.linalg.norm(q-p,axis=1);report.update(opposedFaces=int(reversed_.sum()),minimumAreaRatio=float(ratio.min(initial=1.)),maximumMovementMm=float(displacement.max(initial=0)),p95MovementMm=float(np.percentile(displacement,95)),protectedMaximumMovementMm=float(displacement[locked].max(initial=0)),remainingAliasGapMm=max(float(np.linalg.norm(q[v]-q[v[0]],axis=1).max()) for v in groups))
    adopted=not reversed_.any() and ratio.min(initial=1.)>=.1 and np.isfinite(q).all() and report['protectedMaximumMovementMm']<1e-7
    report['adopted']=bool(adopted)
    result=dict(mesh)
    if adopted:result['position']=q;nn=normals(q,t);result['normal']=nn if mesh['normal'].ndim==2 else nn[t]
    return result,report

def install(output):
    import zone_refit
    from garment_pipeline import read_analysis
    original=zone_refit.reconstruct;out=Path(output);out.mkdir(exist_ok=True)
    def reconstruct(source_path,control_path,analysis_path,snapshot,assets,destination,*args,**kwargs):
        mesh=original(source_path,control_path,analysis_path,snapshot,assets,destination,*args,**kwargs)
        corrected,report=cohere(mesh,read_analysis(analysis_path))
        destination=Path(destination)
        np.savez_compressed(destination/'before-native-coherence.npz',**mesh)
        if report['adopted']:np.savez_compressed(destination/'normal-map-reference.npz',**corrected)
        (out/'audit.json').write_text(json.dumps(report,indent=2));return corrected
    zone_refit.reconstruct=reconstruct
