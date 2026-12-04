"""Joint physical-copy alignment and source-normal orientation preservation."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags,eye,kron

def repair_orientation(mesh,q,groups,locked,canonical,radius=18.):
    from supported_panel_guide import shell_operator
    from compiled_contact_qp_feasible import solve
    p=mesh['position'];t=mesh['triangles'];parent=mesh['sourceFace'];native=mesh['sourcePosition'][parent]
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    before=cross(p);after=cross(q);size=np.linalg.norm(before,axis=1);reference=before/np.maximum(size[:,None],1e-30)
    legacy_bad=(size>1e-10)&((np.sum(before*after,axis=1)<=1e-6*size**2)|(np.linalg.norm(after,axis=1)<.1*size))
    families=np.unique(canonical[parent[legacy_bad]]);family=np.isin(canonical[parent],families)
    # A previously folded copy cannot define the authoritative normal for its
    # partner. Use native simplex orientation only in the conflicting family.
    flat=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],native);flat_cross=np.cross(flat[:,1]-flat[:,0],flat[:,2]-flat[:,0]);flat_size=np.linalg.norm(flat_cross,axis=1)
    reference[family]=flat_cross[family]/np.maximum(flat_size[family,None],1e-30);size[family]=flat_size[family];active=size>1e-10
    def bad_faces(v):
        n=cross(v);projection=np.sum(n*reference,axis=1)
        return np.flatnonzero(active&((projection<=1e-6*size)|(np.linalg.norm(n,axis=1)<.1*size)))
    initial_bad=bad_faces(q)
    if not len(initial_bad):return q,dict(applied=False,initialInvalidFaces=0,remainingInvalidFaces=0)
    count=len(p);parent_vertex=np.arange(count)
    for group in groups:parent_vertex[group]=group[0]
    reps,index=np.unique(parent_vertex,return_inverse=True);P=coo_matrix((np.ones(count),(np.arange(count),index)),shape=(count,len(reps))).tocsr();pinned=np.unique(index[locked]);free=np.setdiff1d(np.arange(len(reps)),pinned)
    D=kron(P[:,free],eye(3),format='csr');K,mass=shell_operator(p,t);H=(P.T@(diags(np.maximum(mass,1e-6))+radius**2*K)@P).tocsc();Q=kron(H[free][:,free],eye(3),format='csc');Q/=max(float(np.median(Q.diagonal())),1e-6)
    current=q.copy();selected=np.zeros(len(t),bool);history=[];start=current.copy();state={}
    edges=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2);edge_length=np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1);star=np.zeros(len(p));np.maximum.at(star,edges[:,0],edge_length);np.maximum.at(star,edges[:,1],edge_length)
    for iteration in range(12):
        bad=bad_faces(current);history.append(int(len(bad)))
        if not len(bad):break
        selected[bad]=True;faces=np.flatnonzero(selected);vertices=t[faces];a=current[vertices[:,1]]-current[vertices[:,0]];b=current[vertices[:,2]]-current[vertices[:,0]];n=reference[faces];g1=np.cross(b,n);g2=np.cross(n,a);gradient=np.stack((-g1-g2,g1,g2),axis=1)
        G=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(faces)),9),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(faces),3*count)).tocsr()@D
        rhs=.1*size[faces]-np.sum(cross(current)[faces]*n,axis=1);authority=np.sqrt(np.asarray(G.multiply(G).sum(1)).ravel());blocked=(authority<=1e-10)&(rhs>1e-8)
        if blocked.any():return q,dict(applied=False,initialInvalidFaces=len(initial_bad),remainingInvalidFaces=len(bad),hardOrientationConflicts=faces[blocked].tolist(),history=history)
        used=authority>1e-10
        try:delta,*_=solve(Q,diags(1/authority[used])@G[used],rhs[used]/authority[used],1e-6,2000,state,np.flatnonzero(used))
        except ValueError as error:return q,dict(applied=False,initialInvalidFaces=len(initial_bad),remainingInvalidFaces=len(bad),solverError=str(error),history=history)
        current+=np.asarray(D@delta).reshape(-1,3)
        excessive=np.linalg.norm(current-start,axis=1)>star+1e-7
        if excessive.any():return q,dict(applied=False,initialInvalidFaces=len(initial_bad),remainingInvalidFaces=len(bad_faces(current)),sourceShapeTrustExceededVertices=np.flatnonzero(excessive).tolist(),history=history)
    remaining=bad_faces(current)
    ratio=np.linalg.norm(cross(current)[active],axis=1)/size[active]
    return current,dict(applied=not len(remaining),initialInvalidFaces=len(initial_bad),remainingInvalidFaces=len(remaining),history=history,maximumAdditionalMovementMm=float(np.linalg.norm(current-start,axis=1).max(initial=0)),nativeOrientationFamilies=families.tolist(),unrelatedOrientationReferencesUnchanged=True,minimumReferenceAreaRatio=float(ratio.min(initial=1.)))

def install(destination,correspondence):
    import dense_physical_sheet_coherence_v13 as dense
    from source_normal_domains import corner_normals
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True);old=dense.align
    def align(mesh,groups,locked=None,radius=18.,proposal_only=False,rotations=None):
        # Pose-stage alignment is already source-orientation guarded downstream.
        if rotations is not None:return old(mesh,groups,locked,radius,proposal_only,rotations)
        locked=np.zeros(len(mesh['position']),bool) if locked is None else np.asarray(locked,bool)
        proposed,audit=old(mesh,groups,locked,radius,True,rotations)
        if audit['adopted']:
            proposed['normal']=corner_normals(mesh,proposed['position'])
            return proposed,audit
        canonical=np.load(correspondence)['canonicalNativeFace']
        q,orientation=repair_orientation(mesh,proposed['position'],groups,locked,canonical,radius)
        audit['legacyPrealignmentOpposedFaces']=audit['opposedFaces']
        audit['opposedFaces']=orientation.get('remainingInvalidFaces',audit['opposedFaces'])
        audit['minimumAreaRatio']=orientation.get('minimumReferenceAreaRatio',audit['minimumAreaRatio'])
        offset=dense.native_offsets(mesh,groups,rotations);gap=max((np.linalg.norm((q-offset)[g]-(q-offset)[g[0]],axis=1).max() for g in groups),default=0.)
        movement=np.linalg.norm(q-mesh['position'],axis=1);audit.update(sourceOrientationRepair=orientation,protectedMaximumMovementMm=float(movement[locked].max(initial=0)),remainingCopyGapMm=float(gap),maximumMovementMm=float(movement.max(initial=0)))
        audit['adopted']=bool(orientation.get('remainingInvalidFaces',1)==0 and np.isfinite(q).all() and audit['protectedMaximumMovementMm']<1e-7 and gap<1e-7)
        if audit['adopted'] or proposal_only:proposed={**proposed,'position':q,'normal':corner_normals(mesh,q)}
        else:proposed=dict(mesh)
        (dest/'reconstruction-source-orientation.json').write_text(json.dumps(audit,indent=2))
        return proposed,audit
    dense.align=align
