"""Experimental support/shape/clearance solver. No native game files are written."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from compare_af_bases import closest_surface
from supported_panel_guide import shell_operator


def polar(a):
    u,_,v=np.linalg.svd(a);sign=np.linalg.det(u@v);u=u.copy();u[...,:,-1]*=sign[...,None];return u@v


def triangle_frames(p):
    if np.any(np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)<1e-10):raise ValueError('Degenerate carrier triangle')
    x=p[:,1]-p[:,0];x/=np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-12)
    z=np.cross(x,p[:,2]-p[:,0]);z/=np.maximum(np.linalg.norm(z,axis=1)[:,None],1e-12);y=np.cross(z,x)
    return np.stack([x,y,z],axis=2)


def carry(points,source_tri,target_tri):
    _,face,bary=closest_surface(points,source_tri)
    original=np.einsum('ni,nij->nj',bary,source_tri[face]);target=np.einsum('ni,nij->nj',bary,target_tri[face])
    rotation=triangle_frames(target_tri[face])@triangle_frames(source_tri[face]).transpose(0,2,1)
    return target+np.einsum('nij,nj->ni',rotation,points-original),rotation,dict(face=face,bary=bary,sourceOffsetMm=np.linalg.norm(points-original,axis=1))


def guided_patch(p,t,seed,fixed,rotation,length=25.):
    """Bending-aware extension of root residuals about a proper support frame."""
    if not fixed.any():raise ValueError('Supported component has no driver')
    K,mass=shell_operator(p,t);known=np.flatnonzero(fixed);free=np.flatnonzero(~fixed)
    R=polar(np.mean(rotation[known],axis=0));a=p[known].mean(0);b=seed[known].mean(0)
    if len(known)>=3:
        x=p[known]-a;y=seed[known]-b
        if np.linalg.svd(x,compute_uv=False)[1]>1e-5:R=polar(y.T@x)
    base=(p-a)@R.T+b;delta=np.zeros_like(p);delta[known]=seed[known]-base[known]
    H=K+length**2*(K@diags(1/np.maximum(mass,1e-12))@K)
    if len(free):delta[free]=spsolve(H[free][:,free].tocsc(),-H[free][:,known]@delta[known])
    q=base+delta;q[known]=seed[known]
    if not np.isfinite(q).all():raise ValueError('Support extension is underdetermined')
    return q


def join_carried(p,t,target,seed,fixed,length=25.):
    """Preserve exact shared controls; extend their residual through the carrier field.

    Carrier proximity is a soft shape target, never permission to move a UV or
    topologically shared attachment. A bending energy avoids a one-ring kink.
    """
    if not fixed.any():return target.copy()
    K,mass=shell_operator(p,t);H=diags(np.maximum(mass,1e-9))+length**2*K+length**4*(K@diags(1/np.maximum(mass,1e-9))@K)
    known=np.flatnonzero(fixed);free=np.flatnonzero(~fixed);d=np.zeros_like(p);d[known]=seed[known]-target[known]
    if len(free):d[free]=spsolve(H[free][:,free].tocsc(),-H[free][:,known]@d[known])
    out=target+d;out[known]=seed[known]
    if not np.isfinite(out).all():raise ValueError('Carrier join is underdetermined')
    return out


def solve(position,triangles,initial,rotation,fixed,report,graph):
    p=np.asarray(position);t=np.asarray(triangles);q=np.array(initial,copy=True);face_zone=graph['faceZone'];zones=report['zones'];done=np.zeros(len(t),bool);records=[]
    # Body/skin controls and shared interfaces get one geometry value, including
    # transitions to a carrier-relative region with an inherited behavior.
    body=np.array([zones[z].get('effectiveModel',zones[z]['model']) in ('body-relative','skin') and zones[z]['model']!='carrier-relative' for z in face_zone])
    body_vertices=np.zeros(len(p),bool);body_vertices[np.unique(t[body])]=True
    done|=body
    for zid in graph['order']:
        zone=zones[zid];faces=np.flatnonzero(face_zone==zid)
        if not len(faces) or body[faces].all():continue
        vertices=np.unique(t[faces]);lookup=np.full(len(p),-1,int);lookup[vertices]=np.arange(len(vertices));local_t=lookup[t[faces]];seed=q[vertices].copy();roots=np.intersect1d(graph['roots'][zid],vertices)
        protected=fixed[vertices]|body_vertices[vertices];shared=np.intersect1d(vertices,np.unique(t[done]));protected[lookup[shared]]=True
        kind=zone.get('carrier',{}).get('kind');parent_faces=None
        if zone.get('carrier'):
            parent_faces=np.flatnonzero(face_zone==zone['carrier']['zone'])
            if not len(parent_faces):raise ValueError('Carrier has no reconstructed cells')
            if kind in ('supported-detail','articulated-trim'):
                ids=roots
            else:ids=vertices
            if not len(ids):raise ValueError('Carrier relation has no support footprint')
            target,R,_=carry(p[ids],p[t[parent_faces]],q[t[parent_faces]])
            # Shared native topology supplies an exact carrier address. A nearest
            # triangle search must never replace that address on layered sheets.
            same=np.isin(ids,np.unique(t[parent_faces]));target[same]=q[ids[same]]
            take=~protected[lookup[ids]];seed[lookup[ids[take]]]=target[take]
            conflict=float(np.linalg.norm(seed[lookup[ids[~take]]]-target[~take],axis=1).max(initial=0))
            if kind not in ('supported-detail','articulated-trim'):
                candidate=join_carried(p[vertices],local_t,target,q[vertices],protected)
                q[vertices]=candidate;q[fixed]=initial[fixed];done[faces]=True
                error=float(np.linalg.norm(candidate[protected]-seed[protected],axis=1).max(initial=0))
                records.append(dict(zone=zid,method='carrier-offset-field-with-shared-boundary-transition',maximumRootErrorMm=error,unconstrainedCarrierBoundaryMismatchMm=conflict,maximumCarrierFieldCorrectionMm=float(np.linalg.norm(candidate-target,axis=1).max(initial=0))));continue
            local_rotation=rotation[vertices].copy();local_rotation[lookup[ids]]=R
        else:local_rotation=rotation[vertices]
        # Limb shells use the body-derived field. Formed/armor panels and free
        # sheets instead extend only supports, preserving authored curvature.
        guided=zone.get('effectiveModel',zone['model'])=='supported-sheet' or kind in ('supported-detail','articulated-trim') or zone['models'].get('formedSupportedPanel') or zone['models'].get('evidence',{}).get('armorJointMass',0)>.2
        if guided:
            protected[lookup[roots]]=True
            widths=[b['widthMm'] for b in report.get('transitions',[]) if zid in b['zones']]
            length=float(np.median(widths)) if widths else 25.
            candidate=guided_patch(p[vertices],local_t,seed,protected,local_rotation,length)
            error=float(np.linalg.norm(candidate[protected]-seed[protected],axis=1).max(initial=0))
            q[vertices]=candidate
        else:error=0.
        q[fixed]=initial[fixed];done[faces]=True
        records.append(dict(zone=zid,method='root-guided-curvature' if guided else 'body-derived-articulated-field',maximumRootErrorMm=error,roots=len(roots),carrierKind=kind))
    if not done.all():raise ValueError('Unsolved zone cells')
    return q,dict(zones=records,maximumProtectedErrorMm=float(np.linalg.norm(q[fixed]-initial[fixed],axis=1).max(initial=0)),allCellsSolved=True,sourceGeometryModified=False)
