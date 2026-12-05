"""Source-addressed skin/clothing constraints for smoothed garment transfer.

The garment analysis supplies skin classification. Source witnesses establish
layer order; no garment names or anatomical masks enter the solve. Corrections
minimize the same 18 mm displacement-smoothing energy, with skin kept fixed.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from clean_reference import normals
from garment_geometry import operator
from reconstruction_layers import witnesses,gaps
from reconstruction_layer_vector import quadratic
from reference_surface import unit


def prepare(position,triangles,analysis,binding,gap_limit=8.):
    skin=np.zeros(len(triangles),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    if not skin.any() or skin.all():return None
    w=witnesses(position,triangles,skin,gap_limit)
    if analysis.get('contactContours'):
        from garment_contact_contours import filter_witnesses
        w,removed=filter_witnesses(w,triangles,analysis['contactContours'])
        print('analyzed contact-contour comparisons excluded',removed,flush=True)
    if not len(w['sourceGapMm']):return None
    R=binding['bodyRotation'];original_normal=w['normal'].copy()
    sr=np.einsum('ni,nijk->njk',w['skinBary'],R[triangles[w['skinFace']]])
    w['normal']=unit(np.einsum('nij,nj->ni',sr,original_normal))
    raw=binding['targetAnchor']+np.einsum('nij,nj->ni',R,position-binding['sourceAnchor'])
    raw_gap=gaps(raw,triangles,w)
    # Do not demand extra thickness when a shape change legitimately reduces
    # positive spacing. A raw overlap must still satisfy the source ordering.
    w['authoredSourceGapMm']=w['sourceGapMm'].copy()
    w['sourceGapMm']=np.where(raw_gap>1e-4,np.minimum(raw_gap,w['sourceGapMm']),w['sourceGapMm'])
    fixed=binding['uvBackedVertex'].astype(bool).copy();fixed[np.unique(triangles[skin])]=True
    direction=np.zeros_like(position)
    for k in range(3):
        np.add.at(direction,triangles[w['clothFace'],k],w['clothBary'][:,k,None]*w['normal'])
    fallback=np.einsum('nij,nj->ni',R,normals(position,triangles))
    direction=np.where((np.linalg.norm(direction,axis=1)>1e-10)[:,None],direction,fallback)
    direction=unit(direction)
    return w,direction,fixed


def enforce(source,triangles,candidate,w,direction,fixed,radius=18.,tolerance=1e-4):
    """Constrain smoothing without changing mapped skin or disabling smoothing."""
    deficit=w['sourceGapMm']-gaps(candidate,triangles,w)
    report=dict(constraints=len(deficit),maximumDeficitBeforeMm=float(max(0,deficit.max())),smoothingRadiusMm=radius)
    if deficit.max()<=tolerance:
        return candidate.copy(),dict(report,iterations=0,maximumMovementMm=0.,maximumDeficitAfterMm=float(max(0,deficit.max())))
    free=~fixed;vertex=np.c_[triangles[w['clothFace']],triangles[w['skinFace']]]
    bary=np.c_[w['clothBary'],-w['skinBary']]
    values=bary*np.einsum('nkj,nj->nk',direction[vertex],w['normal'])
    C=coo_matrix((values.ravel(),(np.repeat(np.arange(len(deficit)),6),vertex.ravel())),shape=(len(deficit),len(source))).tocsr()[:,free]
    authority=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel());used=authority>1e-10
    if np.any(~used&(deficit>tolerance)):raise ValueError('Transfer clearance conflicts with fixed attachments')
    C=diags(1/authority[used])@C[used];bound=deficit[used]/authority[used]
    L,mass=operator(source,triangles);base=(diags(mass)+radius**2*L)[free][:,free]
    # Restrict the vector smoothing Hessian to the local clearance directions.
    Q=sum(diags(direction[free,k])@base@diags(direction[free,k]) for k in range(3)).tocsc()
    Q=Q/max(float(np.median(Q.diagonal())),1e-6)
    # Row normalization changes residual units. Meet the physical gap tolerance
    # before downstream stages can freeze these solved positions as controls.
    solver_tolerance=tolerance/max(1.,float(authority[used].max()))
    x,it,primal,dual=quadratic(Q,C,bound,solver_tolerance,6000)
    correction=np.zeros_like(candidate);correction[free]=x[:,None]*direction[free]
    result=candidate+correction
    cross=lambda v:np.cross(v[triangles[:,1]]-v[triangles[:,0]],v[triangles[:,2]]-v[triangles[:,0]])
    before=cross(candidate);after=cross(result)
    bad=(np.sum(before*after,axis=1)<=0)&(np.linalg.norm(before,axis=1)>1e-9)
    if bad.any():
        # Tangential freedom is added only where the normal-only solution folds.
        from reconstruction_layer_vector import constrain
        repair=np.unique(triangles[bad])
        for _ in range(3):repair=np.unique(triangles[np.isin(triangles,repair).any(1)])
        result,_,fallback=constrain(source,triangles,candidate,np.array([],int),fixed,w,smoothing_mm=radius,cloth_fidelity=1.,tolerance=tolerance/2,directions=direction,repair_vertices=repair)
        report['vectorFallback']=fallback
    remaining=w['sourceGapMm']-gaps(result,triangles,w)
    if remaining.max()>tolerance:raise ValueError('Transfer clearance validation failed')
    if not np.isfinite(result).all():raise ValueError('Nonfinite transfer clearance result')
    assert np.array_equal(result[fixed],candidate[fixed])
    return result,dict(report,iterations=it,primalResidualMm=primal,dualResidual=dual,physicalToleranceMm=tolerance,normalizedSolverTolerance=solver_tolerance,maximumMovementMm=float(np.linalg.norm(result-candidate,axis=1).max()),maximumDeficitAfterMm=float(max(0,remaining.max())))


def enforce_contact(source,triangles,candidate,w,direction,fixed,contact_fixed,skin_transition,skin_faces):
    """Resolve contour targets and clearance before skin targets become hard.

    Clothing controls stay exact. Only analysis-selected skin in the existing
    edge transition may yield; body attachments outside that band stay fixed.
    Original clearance requirements are retained, including positive thickness.
    """
    skin=np.unique(triangles[np.asarray(skin_faces,int)])
    cloth_mask=np.ones(len(triangles),bool);cloth_mask[np.asarray(skin_faces,int)]=False
    cloth=np.unique(triangles[cloth_mask]);release=np.intersect1d(np.setdiff1d(skin,cloth),np.asarray(skin_transition,int))
    joint=fixed.copy();joint[release]=False
    joint[np.intersect1d(np.flatnonzero(contact_fixed),cloth)]=True
    result,report=enforce(source,triangles,candidate,w,direction,joint)
    movement=np.linalg.norm(result-candidate,axis=1)
    report['jointContactControls']=dict(releasedSkinTransitionVertices=len(release),
        maximumSkinTargetCorrectionMm=float(movement[release].max()) if len(release) else 0.,
        fixedOutsideTransitionMovementMm=float(movement[joint].max()) if joint.any() else 0.,
        originalClearanceBudgetRetained=True)
    return result,report


def pack(prepared):
    if prepared is None:return {}
    w,direction,fixed=prepared
    result={'transferClearance_'+k:v for k,v in w.items()}
    result.update(transferClearanceDirection=direction,transferClearanceFixed=fixed)
    return result


def unpack(saved):
    keys=[k for k in saved if k.startswith('transferClearance_')]
    if not keys:return None
    return {k[len('transferClearance_'):]:saved[k] for k in keys},saved['transferClearanceDirection'],saved['transferClearanceFixed'].astype(bool)
