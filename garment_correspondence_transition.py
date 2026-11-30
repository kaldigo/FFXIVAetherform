"""Continue paired body coordinates through UV/fallback boundaries.

Experimental binding construction, not a surface smoothing pass. Native pins
are immutable. Source/target samples, offset and rotation share one atlas address.
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from garment_geometry import operator,body_rotations,project_rotation
from clean_reference import normals
from compare_af_bases import closest_surface
from reference_surface import patches,evaluate


def extend(values,prior,fixed,L,mass,confidence,radius):
    Q=radius**4*(L.T@diags(1/mass)@L)+diags(mass*confidence)
    free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed);out=np.array(prior,copy=True);out[fixed]=values[fixed]
    if len(free):out[free]=spsolve(Q[free][:,free].tocsc(),mass[free,None]*confidence[free,None]*prior[free]-Q[free][:,pins]@out[pins])
    return out


def transition(mesh,binding,atlas,analysis,mapping,lookup_data,radius=18.,donor_evidence=None):
    if radius<=0:raise ValueError('Positive continuation radius required')
    p=mesh['position'];t=mesh['triangles'];skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    ids=np.unique(t[skin]);index=np.full(len(p),-1,int);index[ids]=np.arange(len(ids));tt=index[t[skin]];pp=p[ids]
    trusted=binding['uvBackedVertex'].astype(bool);fixed=trusted.copy();fixed[np.unique(t[~skin])]=True
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);edges,count=np.unique(edges,axis=0,return_counts=True);fixed[np.unique(edges[count==1])]=True
    # No consistent UV claim can be made for conflicting corners; retain them.
    has_any=np.zeros(len(p),bool);cv=lookup_data['cornerVertex'];both=(lookup_data['sourceFace']>=0)&(lookup_data['bodyFace']>=0)
    has_any[np.unique(cv[both])]=True;fixed|=has_any&~trusted
    fixed_local=fixed[ids];free=ids[~fixed_local];L,mass=operator(pp,tt)
    bv=atlas['mappedPosition'];av=atlas['targetPosition'];bt=atlas['bodyTriangles']
    source_controls,_=patches(bv[bt],normals(bv,bt)[bt],bt)
    target_controls,_=patches(av[bt],atlas['targetNormal'],bt)
    vertex_confidence=np.where(mapping['lockedNativeCornerVertex'],1.,np.where(mapping['donorGuidedVertex'],.5,.1))
    prior_face=binding['bodyFace'].copy();prior_bary=binding['bodyBary'].copy();confidence=np.full(len(p),.05);uv_hint=np.zeros(len(p),bool)
    # Use only consistent chart hits; retain their confidence, never promote a
    # donor or estimated hit to an exact UV attachment.
    target_corner=lookup_data['bodyFace'];corner_bary=lookup_data['bodyBary']
    valid=target_corner>=0;sampled=np.full((len(cv),3),np.nan)
    sampled[valid]=evaluate(source_controls,target_corner[valid],corner_bary[valid])
    order=np.argsort(cv,kind='stable');count=np.bincount(cv,minlength=len(p));end=np.cumsum(count);start=np.r_[0,end[:-1]]
    for i in ids:
        if fixed[i]:continue
        hits=order[start[i]:end[i]];hits=hits[valid[hits]]
        if not len(hits) or np.linalg.norm(sampled[hits]-sampled[hits[0]],axis=1).max()>1e-3:continue
        k=hits[0];prior_face[i]=target_corner[k];prior_bary[i]=corner_bary[k];uv_hint[i]=True
        confidence[i]=float(corner_bary[k]@vertex_confidence[bt[target_corner[k]]])
    donor=np.zeros(len(p),bool)
    if donor_evidence is not None:
        donor=np.asarray(donor_evidence['known'],bool)&~fixed
        prior_face[donor]=donor_evidence['bodyFace'][donor];prior_bary[donor]=donor_evidence['bodyBary'][donor]
        confidence[donor]=.5
    prior_source=evaluate(source_controls,prior_face[ids],prior_bary[ids])
    # Exact pin addresses define the boundary condition in the common body
    # chart. Continue chart-offset coordinates, not the finished AF displacement.
    pin_source=evaluate(source_controls,binding['bodyFace'][ids],binding['bodyBary'][ids])
    chart_fixed=fixed_local|donor[ids]
    chart_values=pin_source-pp;chart_values[donor[ids]]=prior_source[donor[ids]]-pp[donor[ids]]
    chart_offset=extend(chart_values,prior_source-pp,chart_fixed,L,mass,confidence[ids],radius)
    query=pp+chart_offset
    face=prior_face.copy();bary=prior_bary.copy();projection_error=np.zeros(len(p))
    project_free=free[~donor[free]];labels=atlas['bodyRegion'][binding['bodyFace'][project_free]]
    for label in np.unique(labels):
        use=project_free[labels==label];faces=np.flatnonzero(atlas['bodyRegion']==label)
        distance,f,b=closest_surface(query[index[use]],bv[bt[faces]])
        face[use]=faces[f];bary[use]=b;projection_error[use]=distance
    source_base=evaluate(source_controls,face[ids],bary[ids]);target_base=evaluate(target_controls,face[ids],bary[ids])
    # Reconcile the dense native source chart with the wrapped chart at exact
    # pins without moving a trusted source anchor or final attachment.
    source_prior=np.zeros_like(pp);source_confidence=np.full(len(ids),.05)
    source_values=binding['sourceAnchor'][ids]-source_base;target_values=binding['effectiveTargetAnchor'][ids]-target_base
    if donor_evidence is not None:
        local_donor=donor[ids]
        source_prior[local_donor]=donor_evidence['sourcePoint'][ids[local_donor]]-source_base[local_donor]
        source_confidence[local_donor]=.5
        source_values[local_donor]=source_prior[local_donor];target_values[local_donor]=0.
    # Use observed donor samples directly, just as the saved body UV mapping
    # did. Continue only the remaining unobserved region; do not smooth known
    # donor coordinates toward an estimated wrapped triangle.
    observed=fixed_local|donor[ids]
    source_residual=extend(source_values,source_prior,observed,L,mass,source_confidence,radius)
    target_residual=extend(target_values,np.zeros_like(pp),observed,L,mass,np.ones(len(ids)),radius)
    source_anchor=source_base+source_residual;target_anchor=target_base+target_residual
    # Derive frames from the calibrated paired surfaces too. Continuing the
    # matrix field with exact native frames avoids retaining an unrelated
    # nearest-surface rotation beside the trusted UV boundary.
    pair_rotation=body_rotations(source_anchor,target_anchor,tt,radius=radius)
    continued_rotation=extend(binding['bodyRotation'][ids].reshape(-1,9),pair_rotation.reshape(-1,9),fixed_local,L,mass,np.ones(len(ids)),radius)
    R=project_rotation(continued_rotation.reshape(-1,3,3))[index[free]]
    result={k:binding[k].copy() for k in binding.files} if hasattr(binding,'files') else {k:v.copy() for k,v in binding.items()}
    result['sourceAnchor'][free]=source_anchor[index[free]]
    if donor_evidence is not None:result['sourceAnchor'][donor]=donor_evidence['sourcePoint'][donor]
    result['targetAnchor'][free]=target_anchor[index[free]];result['effectiveTargetAnchor'][free]=target_anchor[index[free]]
    result['bodyFace'][free]=face[free];result['bodyBary'][free]=bary[free];result['bodyRotation'][free]=R
    # Keep nearest dense-source provenance plus an explicit residual: calibrated
    # source anchors need not lie exactly on a dense source triangle.
    source_trace_residual=np.zeros_like(p)
    for label in np.unique(atlas['bodyRegion'][face[free]]):
        use=free[atlas['bodyRegion'][face[free]]==label];faces=np.flatnonzero(atlas['sourceRegion']==label)
        _,f,b=closest_surface(result['sourceAnchor'][use],atlas['sourcePosition'][atlas['sourceTriangles'][faces]])
        result['sourceFace'][use]=faces[f];result['sourceBary'][use]=b
        foot=np.einsum('ni,nij->nj',b,atlas['sourcePosition'][atlas['sourceTriangles'][faces[f]]]);source_trace_residual[use]=result['sourceAnchor'][use]-foot
    # Untrusted skin UV positions follow the same new body address. Preserve
    # native UV-backed corners and all clothing UVs exactly.
    for k in range(3):
        use=np.flatnonzero(skin&np.isin(t[:,k],free));vertex=t[use,k]
        result['uv'][use,k]=np.einsum('ni,nij->nj',bary[vertex],atlas['targetUv'][face[vertex]])
    result['sourceAnchorResidual']=source_trace_residual
    result['transitionGuidedVertex']=np.zeros(len(p),bool);result['transitionGuidedVertex'][free]=True
    result['donorSourceGuidedVertex']=donor
    for key in ['sourceAnchor','targetAnchor','effectiveTargetAnchor','bodyRotation','sourceFace','sourceBary','bodyFace','bodyBary','uvBackedVertex']:
        assert np.array_equal(result[key][trusted],binding[key][trusted])
    offset=p-result['sourceAnchor'];initial=result['effectiveTargetAnchor']+np.einsum('nij,nj->ni',result['bodyRotation'],offset)
    old=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],p-binding['sourceAnchor'])
    move=np.linalg.norm(initial-old,axis=1)
    data=dict(fixedVertex=fixed,freeVertex=free,uvHintVertex=uv_hint,confidence=confidence,chartQuery=query,sourceResidual=source_residual,targetResidual=target_residual,
              sourceProjectionErrorMm=projection_error,sourceAnchorTraceResidual=source_trace_residual,movementFromOldInitialMm=move)
    donor_error=np.linalg.norm(result['sourceAnchor'][donor]-donor_evidence['sourcePoint'][donor],axis=1) if donor_evidence is not None and donor.any() else np.array([])
    report=dict(continuationRadiusMm=radius,guidedSkinVertices=len(free),uvHintsUsed=int(uv_hint[free].sum()),donorSourceEvidenceVertices=int(donor.sum()),trustedUvVertices=int(trusted.sum()),
                donorSourceResidualP95Mm=float(np.percentile(donor_error,95)) if len(donor_error) else 0.,
                trustedInitialMaximumChangeMm=float(move[trusted].max()),fixedInitialMaximumChangeMm=float(move[fixed].max()),
                maximumInitialChangeMm=float(move.max()),p95GuidedInitialChangeMm=float(np.percentile(move[free],95)),
                sourceAnchorTraceResidualMaximumMm=float(np.linalg.norm(source_trace_residual,axis=1).max()),
                confidenceWeights=dict(native=1.,donor=.5,estimated=.1,geometricFallback=.05),
                note='Continue source-body chart coordinates with biharmonic regularity and confidence-weighted priors. Evaluate paired source/target at one updated atlas address, derive rotations from the calibrated pair and continue with exact native frames; recompute source offset. Dense/wrapped chart residuals preserve trusted anchors. No final-surface smoothing.')
    return result,data,report
