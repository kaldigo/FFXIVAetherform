"""Resolve discretization conflicts between generated skin attachment samples.

Original native UV corners and body-interface pins are authoritative. Generated
samples can need a small common surface correction where independently sampled
curved patches intersect. Corrections are bounded by measured local patch error.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags


def repair(mesh,analysis,atlas,binding,plain,canonical=None):
    from attachment_edge_compatibility import incompatible_edges
    from native_contact_history import original_contacts
    from finite_contact_jacobian import fast_witness_jacobian
    from zone_solve import triangle_frames
    from zone_layers import shell_operator
    from compiled_contact_qp_feasible import solve
    t=mesh['triangles'];p=mesh['position'];native=mesh['sourceFace'];skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True
    # Only real, source-separated attachment intersections are candidates.
    inherited=original_contacts(mesh)
    _,records,q=incompatible_edges(mesh,binding,skin,inherited)
    if not records:return binding,dict(accepted=True,initialEdgeCrossings=0,changedVertices=[],maximumMovementMm=0.)
    original=q.copy();native_vertex=np.zeros(len(p),bool);native_vertex[np.unique(t[mesh['sourceBarycentric'].max(2)>1-1e-8])]=True
    fixed=binding['uvBackedVertex'].copy();fixed[np.unique(t[skin])]=True
    protected=native_vertex|binding.get('canonicalBodyCutVertex',np.zeros(len(p),bool))
    if 'nativeSkinFace' in binding:protected[np.unique(t[binding['nativeSkinFace']])]=True
    vertices=np.unique(t[np.array([r['faces'] for r in records]).ravel()])
    patch=np.unique(t[np.isin(t,vertices).any(1)]);eligible=np.zeros(len(p),bool);eligible[patch]=fixed[patch]&~protected[patch]
    representatives=np.arange(len(p));groups=[]
    if canonical is not None:
        from dense_physical_sheet_points import groups as physical_groups
        groups=physical_groups(mesh,canonical)
        for group in groups:
            if eligible[group].any() and not protected[group].any():eligible[group]=fixed[group]
            else:eligible[group]=False
            representatives[group]=group[0]
    free=np.flatnonzero(eligible)
    if not len(free):raise ValueError('Attachment crossing involves only authoritative native/interface corners')
    _,index=np.unique(representatives[free],return_inverse=True)
    D=coo_matrix((np.ones(3*len(free)),((free[:,None]*3+np.arange(3)).ravel(),(index[:,None]*3+np.arange(3)).ravel())),shape=(3*len(p),3*(index.max()+1))).tocsr()
    K,mass=shell_operator(p,t);Q=diags(np.maximum(mass,1e-6))+6.**2*K
    from scipy.sparse import kron,eye
    H=(D.T@kron(Q,eye(3),format='csr')@D).tocsc()
    # The correction budget comes from the local curved-vs-linear reference
    # discrepancy, not a global garment offset or user-tuned movement cap.
    body=atlas['bodyTriangles'];target=atlas.get('nativeTargetPosition',atlas['targetPosition'])
    flat=np.einsum('ni,nij->nj',binding['bodyBary'],target[body[binding['bodyFace']]])
    approximation=np.linalg.norm(original-flat,axis=1)
    reference_error=float(approximation[free].max(initial=0))
    near_plane=max(min(abs(float(v)) for v in r['distanceMm']) for r in records)
    local_error=max(reference_error,near_plane)
    trust=local_error+.01
    history=[]
    for iteration in range(12):
        temporary=dict(binding,effectiveTargetAnchor=binding['effectiveTargetAnchor']+(q-original))
        _,records,_=incompatible_edges(mesh,temporary,skin,inherited)
        history.append(len(records))
        if not records:break
        matrices=[];bounds=[]
        for child,host in sorted({tuple(r['faces']) for r in records}):
            source=p[t[[child,host]]];raw=mesh['sourcePosition'][native[host]];winding=float(np.sign(np.cross(raw[1]-raw[0],raw[2]-raw[0])@mesh['sourceNormal'][native[host]].mean(0)))
            if not winding:raise ValueError('Attachment host has no native outward side')
            coordinates=np.array([0.,0.,winding]);axis=triangle_frames(source[1:])[0]@coordinates
            finite=plain(p,q,t,np.array([[child,host]]),skin,cache={(child,host):(source,axis,triangle_frames(source[1:])[0].T)})
            if finite is None:continue
            F,_=finite;n=triangle_frames(q[t[host]][None])[0]@coordinates;columns=(t[child,:,None]*3+np.arange(3)).ravel();bc=np.einsum('nvi,i->nv',F[:,columns].toarray().reshape(-1,3,3),n)
            value,gradient=fast_witness_jacobian(q[t[[child,host]]],bc,source,axis,coordinates,np.ones(len(bc),bool))
            verts=np.tile(np.r_[t[child],t[host]],(len(bc),1));J=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(bc)),18),(verts[:,:,None]*3+np.arange(3)).ravel())),shape=(len(bc),3*len(p))).tocsr()
            matrices.append(J@D);bounds.append(.01-value)
        if not matrices:break
        from scipy.sparse import vstack
        C=vstack(matrices,format='csr');b=np.concatenate(bounds);authority=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel());live=authority>1e-10
        if np.any(~live&(b>1e-6)):raise ValueError('Attachment sampling contains an authoritative native-only conflict')
        delta,*_=solve(H,diags(1/authority[live])@C[live],b[live]/authority[live],1e-6,2000)
        q+=np.asarray(D@delta).reshape(-1,3)
        if np.linalg.norm(q-original,axis=1).max(initial=0)>trust:raise ValueError('Attachment correction exceeds measured local reference approximation error')
        oldnormal=np.cross(original[t[:,1]]-original[t[:,0]],original[t[:,2]]-original[t[:,0]]);newnormal=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
        if np.any((oldnormal*newnormal).sum(1)<=0):raise ValueError('Attachment compatibility changed face orientation')
    if records:raise ValueError('Generated attachment sampling compatibility did not converge')
    movement=np.linalg.norm(q-original,axis=1);changed=np.flatnonzero(movement>1e-9)
    if np.any(movement[protected]>1e-9):raise ValueError('Attachment compatibility moved a native or interface pin')
    result=dict(binding,effectiveTargetAnchor=binding['effectiveTargetAnchor']+(q-original))
    return result,dict(accepted=True,initialEdgeCrossings=history[0],remainingEdgeCrossings=0,history=history,changedVertices=changed.tolist(),maximumMovementMm=float(movement.max(initial=0)),rmsMovementMm=float(np.sqrt(np.mean(movement[changed]**2))) if len(changed) else 0.,localReferenceApproximationBudgetMm=trust,maximumGeneratedReferenceDeviationMm=reference_error,initialNearPlaneDistanceMm=near_plane,nativeUvCornersMoved=False,bodyInterfacePinsMoved=False,textureUvsChanged=False,topologyChanged=False)


def install(engine,correspondence,output):
    import zone_binding,zone_refit
    namespace=dict(__file__=str(Path(engine)/'tools/zone-analysis/zone_adaptive_contacts.py'));exec(Path(namespace['__file__']).read_text(),namespace)
    plain=namespace['source_contact_rows'];original=zone_binding.bind;dest=Path(output);dest.mkdir(parents=True,exist_ok=True);calls=0
    def bind(mesh,analysis,atlas,*args,**kwargs):
        nonlocal calls
        binding,report=original(mesh,analysis,atlas,*args,**kwargs)
        canonical=np.load(correspondence)['canonicalNativeFace']
        binding,audit=repair(mesh,analysis,atlas,binding,plain,canonical)
        report['attachmentSamplingCompatibility']=audit;(dest/f'call-{calls}.json').write_text(json.dumps(audit,indent=2));calls+=1
        return binding,report
    zone_binding.bind=bind;zone_refit.bind=bind
