"""Experimental support/shape/clearance solver. No native game files are written."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from compare_af_bases import closest_surface
from supported_panel_guide import shell_operator


def polar(a):
    u,_,v=np.linalg.svd(a);sign=np.linalg.det(u@v);u=u.copy();u[...,:,-1]*=sign[...,None];return u@v


class DegenerateCarrierError(ValueError):
    """A carrier frame is undefined for this geometry."""


def triangle_frames(p):
    if np.any(np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)<1e-10):raise DegenerateCarrierError('Degenerate carrier triangle')
    x=p[:,1]-p[:,0];x/=np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-12)
    z=np.cross(x,p[:,2]-p[:,0]);z/=np.maximum(np.linalg.norm(z,axis=1)[:,None],1e-12);y=np.cross(z,x)
    return np.stack([x,y,z],axis=2)


def carry(points,source_tri,target_tri):
    _,face,bary=closest_surface(points,source_tri)
    original=np.einsum('ni,nij->nj',bary,source_tri[face]);target=np.einsum('ni,nij->nj',bary,target_tri[face])
    rotation=triangle_frames(target_tri[face])@triangle_frames(source_tri[face]).transpose(0,2,1)
    return target+np.einsum('nij,nj->ni',rotation,points-original),rotation,dict(face=face,bary=bary,sourceOffsetMm=np.linalg.norm(points-original,axis=1))


def guided_patch(p,t,seed,fixed,rotation,length=25.,shared_frame=None,return_frame=False):
    """Bending-aware extension of root residuals about a proper support frame."""
    if not fixed.any():raise ValueError('Supported component has no driver')
    K,mass=shell_operator(p,t);known=np.flatnonzero(fixed);free=np.flatnonzero(~fixed)
    R=polar(np.mean(rotation[known],axis=0));a=p[known].mean(0);b=seed[known].mean(0)
    if len(known)>=3:
        x=p[known]-a;y=seed[known]-b
        # A curved but nearly linear rim does not reliably observe twist.
        # Regularize the support covariance toward its transported body/carrier
        # frame instead of amplifying millimetre noise along a metre-long sheet.
        leverage=len(known)*float(np.mean(np.sum((p-a)**2,axis=1)))
        prior=.05*max(float(np.sum(x*x)),leverage)
        R=polar(y.T@x+prior*R)
    base=(p-a)@R.T+b;delta=np.zeros_like(p);delta[known]=seed[known]-base[known]
    if shared_frame is not None:
        R,b=shared_frame;base=(p-a)@R.T+b;delta[known]=seed[known]-base[known]
    # Screen root residuals: their local slope must not become an unconstrained
    # affine extrapolation all the way to the free hem.
    H=diags(np.maximum(mass,1e-12))/length**2+K+length**2*(K@diags(1/np.maximum(mass,1e-12))@K)
    if len(free):delta[free]=spsolve(H[free][:,free].tocsc(),-H[free][:,known]@delta[known])
    q=base+delta;q[known]=seed[known]
    if not np.isfinite(q).all():raise ValueError('Support extension is underdetermined')
    return (q,R) if return_frame else q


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


def joint_driven_frame(position,target,rotation):
    """A detached armor shell is driven by its rig, not an invented fastening."""
    a=position.mean(0);b=target.mean(0);x=position-a;y=target-b
    prior=polar(rotation.mean(0));scale=max(float(np.sum(x*x)),1e-12)
    R=polar(y.T@x+.05*scale*prior)
    return x@R.T+b,R


def solve(position,triangles,initial,rotation,fixed,report,graph):
    p=np.asarray(position);t=np.asarray(triangles);q=np.array(initial,copy=True);face_zone=graph['faceZone'];zones=report['zones'];done=np.zeros(len(t),bool);records=[]
    # Body/skin controls and shared interfaces get one geometry value, including
    # transitions to a carrier-relative region with an inherited behavior.
    body=np.array([zones[z].get('effectiveModel',zones[z]['model']) in ('body-relative','skin') and zones[z]['model']!='carrier-relative' for z in face_zone])
    body_vertices=np.zeros(len(p),bool);body_vertices[np.unique(t[body])]=True
    # A static body surface's local normal rotation is not a gravity rotation.
    # Independent hanging sheets share the assembly frame; applying each local
    # breast/hip normal frame to the whole sheet fans out its free hem.
    frame_ids=np.flatnonzero(body_vertices)
    if not len(frame_ids):frame_ids=np.arange(len(p))
    assembly=polar(np.mean(rotation[frame_ids],axis=0))
    if len(frame_ids)>=3:
        x=p[frame_ids]-p[frame_ids].mean(0);y=initial[frame_ids]-initial[frame_ids].mean(0)
        assembly=polar(y.T@x+.01*float(np.sum(x*x))*assembly)
    translation=(initial[frame_ids]-p[frame_ids]@assembly.T).mean(0);shared_frames={}
    if graph.get('pairedSupports'):
        source_normal=np.asarray(report['symmetry']['planeNormal']);reflection=assembly@(np.eye(3)-2*np.outer(source_normal,source_normal))@assembly.T
        for relation in graph['pairedSupports']:
            a,b=relation['zones'];ra,rb=graph['roots'][a],graph['roots'][b]
            if not len(ra) or not len(rb):continue
            ca,cb=p[ra].mean(0),p[rb].mean(0);da=initial[ra].mean(0)-(assembly@ca+translation);db=initial[rb].mean(0)-(assembly@cb+translation);common=(da+reflection@db)/2
            shared_frames[a]=(assembly,assembly@ca+translation+common);shared_frames[b]=(assembly,assembly@cb+translation+reflection@common)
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
            if kind in ('supported-detail','articulated-trim','articulated-continuation'):
                ids=roots
            else:ids=vertices
            if not len(ids) and kind=='articulated-continuation':
                # Sheet-wide rig evidence can classify a zone as a limb
                # continuation even when its own cells contain no contact rim.
                # Its articulated body field remains the driver. Preserve the
                # analyzed relation without fabricating a local fastening.
                q[vertices]=seed;q[fixed]=initial[fixed];done[faces]=True
                records.append(dict(zone=zid,method='body-derived-articulated-field-no-local-rim',maximumRootErrorMm=0.,roots=0,carrierKind=kind,mechanicalFasteningInferred=False))
                continue
            if not len(ids):raise ValueError('Carrier relation has no support footprint')
            target,R,_=carry(p[ids],p[t[parent_faces]],q[t[parent_faces]])
            # Shared native topology supplies an exact carrier address. A nearest
            # triangle search must never replace that address on layered sheets.
            same=np.isin(ids,np.unique(t[parent_faces]));target[same]=q[ids[same]]
            take=~protected[lookup[ids]];seed[lookup[ids[take]]]=target[take]
            conflict=float(np.linalg.norm(seed[lookup[ids[~take]]]-target[~take],axis=1).max(initial=0))
            if kind=='articulated-continuation':
                # A contact rim does not establish a surface address for the
                # whole limb piece. Keep its body-derived field and extend only
                # the residual needed to join its carrier at the support rim.
                held=protected.copy();held[lookup[ids]]=True
                candidate=join_carried(p[vertices],local_t,initial[vertices],seed,held)
                q[vertices]=candidate;q[fixed]=initial[fixed];done[faces]=True
                records.append(dict(zone=zid,method='body-derived-field-with-carrier-rim',maximumRootErrorMm=float(np.linalg.norm(candidate[held]-seed[held],axis=1).max(initial=0)),unconstrainedCarrierBoundaryMismatchMm=conflict))
                continue
            if kind not in ('supported-detail','articulated-trim'):
                candidate=join_carried(p[vertices],local_t,target,q[vertices],protected)
                q[vertices]=candidate;q[fixed]=initial[fixed];done[faces]=True
                error=float(np.linalg.norm(candidate[protected]-seed[protected],axis=1).max(initial=0))
                records.append(dict(zone=zid,method='carrier-offset-field-with-shared-boundary-transition',maximumRootErrorMm=error,unconstrainedCarrierBoundaryMismatchMm=conflict,maximumCarrierFieldCorrectionMm=float(np.linalg.norm(candidate-target,axis=1).max(initial=0))));continue
            local_rotation=rotation[vertices].copy();local_rotation[lookup[ids]]=R
        else:
            hanging=zone.get('effectiveModel',zone['model'])=='supported-sheet'
            local_rotation=np.broadcast_to(assembly,(len(vertices),3,3)) if hanging else rotation[vertices]
        # Limb shells use the body-derived field. Formed/armor panels and free
        # sheets instead extend only supports, preserving authored curvature.
        guided=zone.get('effectiveModel',zone['model'])=='supported-sheet' or kind in ('supported-detail','articulated-trim') or zone['models'].get('formedSupportedPanel') or zone['models'].get('evidence',{}).get('armorJointMass',0)>.2
        if guided:
            protected[lookup[roots]]=True
            if not protected.any() and zone.get('effectiveModel',zone['model'])=='articulated-shell' and zone['models'].get('evidence',{}).get('armorJointMass',0)>.2:
                candidate,source_frame=joint_driven_frame(p[vertices],seed,local_rotation)
                q[vertices]=candidate;q[fixed]=initial[fixed];done[faces]=True
                records.append(dict(zone=zid,method='joint-driven-rigid-body-field',maximumRootErrorMm=0.,roots=0,sourceFrame=source_frame.tolist(),mechanicalFasteningInferred=False))
                continue
            widths=[b['widthMm'] for b in report.get('transitions',[]) if zid in b['zones']]
            length=float(np.median(widths)) if widths else 25.
            frame=shared_frames.get(zid)
            if frame is not None:
                # The screened residual still retains every exact root value.
                # Only the far-field driver is shared across verified mirrors.
                root_centre=p[roots].mean(0);known_centre=p[vertices[protected]].mean(0);frame=(frame[0],frame[1]+frame[0]@(known_centre-root_centre))
            candidate,source_frame=guided_patch(p[vertices],local_t,seed,protected,local_rotation,length,frame,return_frame=True)
            error=float(np.linalg.norm(candidate[protected]-seed[protected],axis=1).max(initial=0))
            q[vertices]=candidate
        else:error=0.
        q[fixed]=initial[fixed];done[faces]=True
        record=dict(zone=zid,method='root-guided-curvature' if guided else 'body-derived-articulated-field',maximumRootErrorMm=error,roots=len(roots),carrierKind=kind)
        if guided:record['sourceFrame']=source_frame.tolist()
        records.append(record)
    if not done.all():raise ValueError('Unsolved zone cells')
    return q,dict(zones=records,maximumProtectedErrorMm=float(np.linalg.norm(q[fixed]-initial[fixed],axis=1).max(initial=0)),allCellsSolved=True,sourceGeometryModified=False,pairedSupportDrivers=graph.get('pairedSupports',[]),assemblyFrame=assembly.tolist())
