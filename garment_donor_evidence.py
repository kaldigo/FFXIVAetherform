"""Recover saved donor UV evidence omitted by the native-only source atlas.

The caller supplies body-region labels and the existing coverage-ranked donor
policy. No garment names, anatomical boxes or new donor estimates are created.
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from garment_geometry import operator,body_rotations,project_rotation
from reference_surface import patches,evaluate


def collect(mesh,binding,atlas,lookup_data,donor_lookup,priority,regions):
    if not np.array_equal(donor_lookup.vf['triangles'],atlas['sourceTriangles']) or not np.array_equal(donor_lookup.vf['position'],atlas['sourcePosition']):
        raise ValueError('Donor lookup source body differs from the binding atlas')
    p=mesh['position'];cv=lookup_data['cornerVertex'];n=len(p);query=np.zeros((n,2));available=np.zeros(n,bool)
    body_face=np.full(n,-1,int);body_bary=np.zeros((n,3));conflict=np.zeros(n,bool)
    order=np.argsort(cv,kind='stable');count=np.bincount(cv,minlength=n);end=np.cumsum(count);start=np.r_[0,end[:-1]]
    for i in np.unique(cv):
        if binding['uvBackedVertex'][i]:continue
        hits=order[start[i]:end[i]];hits=hits[lookup_data['bodyFace'][hits]>=0]
        if not len(hits):continue
        # The same source UV must identify one branch; conflicting native
        # corners stay on the old binding until separately resolved.
        uv=lookup_data['query'][hits]
        if np.linalg.norm(uv-uv[0],axis=1).max()>1e-7:conflict[i]=True;continue
        k=hits[0];query[i]=uv[0];available[i]=True;body_face[i]=lookup_data['bodyFace'][k];body_bary[i]=lookup_data['bodyBary'][k]
    known=np.zeros(n,bool);source_point=np.zeros_like(p);source_face=np.full(n,-1,int);source_bary=np.zeros((n,3));distance=np.zeros(n);owner=np.full(n,'',dtype='<U48');canonical=query.copy()
    for region in np.unique(np.asarray(regions)[available]):
        for key in priority.get(str(region),[]):
            ids=np.flatnonzero(available&~known&(np.asarray(regions)==region))
            if not len(ids):break
            points,found,canon=donor_lookup.sample(key,query[ids]);use=ids[found]
            if not len(use):continue
            point,face,bary,dist=donor_lookup.bind(key,points[found])
            source_point[use]=point;source_face[use]=face;source_bary[use]=bary;distance[use]=dist;owner[use]=key;known[use]=True;canonical[use]=canon[found]
    return dict(known=known,sourcePoint=source_point,sourceFace=source_face,sourceBary=source_bary,bodyFace=body_face,bodyBary=body_bary,queryUv=query,canonicalUv=canonical,owner=owner,projectionDistanceMm=distance,ambiguousVertex=conflict)


def apply_to_binding(mesh,binding,atlas,analysis,evidence,radius=18.):
    """Restore donor observations to the original binding algorithm.

    Existing native UV anchors are bitwise immutable. Donor-covered skin uses
    the saved source address and paired AF UV address, including body rotation.
    The old screened field is recomputed only for genuinely unobserved gear.
    """
    result={k:binding[k].copy() for k in binding.files} if hasattr(binding,'files') else {k:v.copy() for k,v in binding.items()}
    native=binding['uvBackedVertex'].astype(bool);donor=np.asarray(evidence['known'],bool)&~native;use=np.flatnonzero(donor)
    result['sourceAnchor'][use]=evidence['sourcePoint'][use];result['sourceFace'][use]=evidence['sourceFace'][use];result['sourceBary'][use]=evidence['sourceBary'][use]
    face=evidence['bodyFace'][use];bary=evidence['bodyBary'][use];bt=atlas['bodyTriangles']
    controls,_=patches(atlas['targetPosition'][bt],atlas['targetNormal'],bt)
    result['targetAnchor'][use]=evaluate(controls,face,bary);result['bodyFace'][use]=face;result['bodyBary'][use]=bary
    R=body_rotations(atlas['mappedPosition'],atlas['targetPosition'],bt)
    result['bodyRotation'][use]=project_rotation(np.einsum('ni,nijk->njk',bary,R[bt[face]]))
    fixed=native|donor;p=mesh['position'];t=mesh['triangles'];L,mass=operator(p,t);Q=diags(mass)+radius**2*L
    delta=result['targetAnchor']-result['sourceAnchor'];smoothed=delta.copy();free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed)
    if len(free):smoothed[free]=spsolve(Q[free][:,free].tocsc(),mass[free,None]*delta[free]-Q[free][:,pins]@delta[pins])
    result['effectiveTargetAnchor']=result['sourceAnchor']+smoothed;result['effectiveTargetAnchor'][fixed]=result['targetAnchor'][fixed]
    result['uvBackedVertex']=fixed;result['nativeUvBackedVertex']=native;result['donorSourceGuidedVertex']=donor
    skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    for k in range(3):
        faces=np.flatnonzero(skin&donor[t[:,k]]);v=t[faces,k]
        result['uv'][faces,k]=np.einsum('ni,nij->nj',result['bodyBary'][v],atlas['targetUv'][result['bodyFace'][v]])
    for key in ['sourceAnchor','targetAnchor','effectiveTargetAnchor','sourceFace','sourceBary','bodyFace','bodyBary','bodyRotation']:
        assert np.array_equal(result[key][native],binding[key][native])
    old=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],p-binding['sourceAnchor'])
    initial=result['effectiveTargetAnchor']+np.einsum('nij,nj->ni',result['bodyRotation'],p-result['sourceAnchor']);move=np.linalg.norm(initial-old,axis=1)
    data=dict(fixedVertex=fixed,freeVertex=np.flatnonzero(~fixed),donorSourceVertex=donor,movementFromOldInitialMm=move)
    report=dict(method='Original binding with restored native-plus-donor UV source evidence',trustedUvVertices=int(native.sum()),donorSourceEvidenceVertices=int(donor.sum()),
                totalUvObservedVertices=int(fixed.sum()),trustedInitialMaximumChangeMm=float(move[native].max()),maximumInitialChangeMm=float(move.max()),
                donorSourceResidualP95Mm=0.,note='Use donor source samples exactly with paired target UV locations and atlas body rotations. Native source/target anchors and frames unchanged. Original 18 mm displacement extension remains only on unobserved geometry. No coordinate continuation or surface smoothing added.')
    return result,data,report
