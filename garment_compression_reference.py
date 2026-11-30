"""Separate source body bends from compression before transferring to AF.

Broad normal baselines share the same skin topology and physical support.
Only body detail also present in the gear may be removed from gear detail.
The reconstructed compression height supplies both target slopes and heights.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from garment_geometry import operator
from reference_surface import unit,areas,patches,evaluate
from clean_reference import normals
from compare_af_bases import closest_surface


def remove_shared_bend(gear_detail,body_detail):
    """Never manufacture an inverse fold by subtracting absent body detail."""
    amount=np.clip(np.sum(gear_detail*body_detail,axis=1)/np.maximum(np.sum(body_detail**2,axis=1),1e-12),0,1)
    return gear_detail-amount[:,None]*body_detail,amount


def broad_normals(p,t,skin,gear,body,radius):
    ids,inverse=np.unique(t[skin],return_inverse=True);tri=inverse.reshape(-1,3)
    L,mass=operator(p[ids],tri);Q=diags(mass)+radius**2*L
    smooth=spsolve(Q.tocsc(),mass[:,None]*np.c_[gear[ids],body[ids]])
    result=[]
    for values,original in [(smooth[:,:3],gear),(smooth[:,3:],body)]:
        safe=np.linalg.norm(values,axis=1)>1e-8;v=original.copy();v[ids[safe]]=unit(values[safe]);result.append(v)
    return result


def source_height(p,t,skin,analysis,anchors,height,gradient,radius,fidelity=None):
    """Fit a scalar compression height, preserving broad thickness and joins."""
    L,mass=operator(p,t);rows=[];cols=[];values=[]
    reliability=np.ones(len(p)) if fidelity is None else np.maximum(fidelity,1e-6)
    data_weight=mass/radius**2*reliability;rhs=data_weight*height
    area=areas(p[t]);valid=skin.copy()
    for i,j in [(0,1),(1,2),(2,0)]:
        a=t[:,i];b=t[:,j];e=anchors[b]-anchors[a];length2=np.sum(e*e,axis=1)
        weight=np.where(valid&(length2>1e-8),area/np.maximum(length2,1e-8),0.)
        desired=np.sum(.5*(gradient[a]+gradient[b])*e,axis=1)
        rows.extend([a,b,a,b]);cols.extend([a,b,b,a]);values.extend([weight,weight,-weight,-weight])
        np.add.at(rhs,a,-weight*desired);np.add.at(rhs,b,weight*desired)
    Q=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(p),len(p))).tocsr()+diags(data_weight)
    fixed=np.ones(len(p),bool);fixed[np.unique(t[skin])]=False;fixed[np.unique(t[~skin])]=True
    for curve in analysis.get('curves',[]):
        if curve['kind'] in ['material_boundary','open_boundary']:fixed[np.asarray(curve['vertices'],int)]=True
    edge=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);e,count=np.unique(edge,axis=0,return_counts=True);fixed[np.unique(e[count==1])]=True
    free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed);out=height.copy()
    if len(free):out[free]=spsolve(Q[free][:,free].tocsc(),rhs[free]-Q[free][:,pins]@height[pins])
    return out,fixed


def height_slopes(body,t,height,normal,skin):
    """Surface gradient of the same height used by the position reference."""
    e1=body[t[:,1]]-body[t[:,0]];e2=body[t[:,2]]-body[t[:,0]];n=unit(normal[t].mean(1))
    u=e1-n*np.sum(e1*n,axis=1)[:,None]
    fallback=unit(np.cross(n,np.eye(3)[np.argmin(abs(n),axis=1)]));u=unit(np.where((np.linalg.norm(u,axis=1)>1e-9)[:,None],u,fallback));v=np.cross(n,u)
    A=np.stack((np.c_[np.sum(e1*u,axis=1),np.sum(e1*v,axis=1)],np.c_[np.sum(e2*u,axis=1),np.sum(e2*v,axis=1)]),axis=1)
    sigma=np.linalg.svd(A,compute_uv=False);valid=skin&(sigma[:,-1]>1e-6)&(sigma[:,0]/np.maximum(sigma[:,-1],1e-12)<100)
    dh=height[t[:,1:]]-height[t[:,0,None]];g=np.einsum('nij,nj->ni',np.linalg.pinv(A,rcond=1e-6),dh)
    face=g[:,0,None]*u+g[:,1,None]*v
    out=np.zeros_like(body);weight=np.zeros(len(body));area=areas(body[t])
    for k in range(3):np.add.at(out,t[valid,k],face[valid]*area[valid,None]);np.add.at(weight,t[valid,k],area[valid])
    has=weight>1e-12;out[has]/=weight[has,None];out-=normal*np.sum(out*normal,axis=1)[:,None]
    return out,valid


def build(mesh,binding,atlas,analysis,source_mode='authored',baseline_radius=12.,height_radius=6.,target_position=None):
    if baseline_radius<=0 or height_radius<=0:raise ValueError('Reference support lengths must be positive')
    from garment_surface_reference import _legacy_references
    ref,meta=_legacy_references(mesh,binding,atlas,analysis,source_mode)
    p=mesh['position'];t=mesh['triangles'];skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    if not skin.any():return ref,dict(meta,construction='separated',note='No analysis-classified skin')
    ng=ref['sourceGearNormal'];nt=ref['bodyNormal'].copy()
    # A UV attachment is a correspondence, not necessarily a normal foot.
    # Compression must be measured against the local physical source surface.
    source=atlas['sourcePosition'];tri=atlas['sourceTriangles'];normal=normals(source,tri)
    foot=binding['sourceAnchor'].copy();ns=ref['sourceBodyNormal'].copy()
    sf=binding['sourceFace'].copy();sb=binding['sourceBary'].copy();ids=np.unique(t[skin])
    region=atlas['sourceRegion'] if 'sourceRegion' in atlas else np.zeros(len(tri),int)
    for label in np.unique(region[sf[ids]]):
        vertices=ids[region[sf[ids]]==label];faces=np.flatnonzero(region==label)
        _,f,b=closest_surface(p[vertices],source[tri[faces]])
        sf[vertices]=faces[f];sb[vertices]=b
        foot[vertices]=np.einsum('ni,nij->nj',b,source[tri[faces[f]]])
        ns[vertices]=unit(np.einsum('ni,nij->nj',b,normal[tri[faces[f]]]))
    # The target reference is local to the posed/fitted gear as well. UV
    # offsets must not become an unintended surface parameterization for
    # compression gradients, especially on a body bend.
    target=atlas['targetPosition'];bt=atlas['bodyTriangles'];tf=binding['bodyFace'].copy();tb=binding['bodyBary'].copy()
    target_point=ref['targetBodyPosition'].copy();query=ref['referencePosition'] if target_position is None else target_position
    target_region=atlas['bodyRegion'] if 'bodyRegion' in atlas else np.zeros(len(bt),int)
    controls,_=patches(target[bt],atlas['targetNormal'],bt)
    for label in np.unique(target_region[tf[ids]]):
        vertices=ids[target_region[tf[ids]]==label];faces=np.flatnonzero(target_region==label)
        _,f,b=closest_surface(query[vertices],target[bt[faces]])
        tf[vertices]=faces[f];tb[vertices]=b
        target_point[vertices]=evaluate(controls,faces[f],b)
        nt[vertices]=unit(np.einsum('ni,nij->nj',b,atlas['targetNormal'][faces[f]]))
    raw_target_normal=nt.copy();raw_target_point=target_point.copy()
    # Match source/target normal support. Small anatomical/internal-body
    # details must not enter the broad fitting envelope as garment creases.
    nt,_=broad_normals(query,t,skin,nt,nt,baseline_radius)
    from garment_body_envelope import envelope
    target_point,envelope_report=envelope(query,target_point,nt,t,skin,baseline_radius)
    gear_base,body_base=broad_normals(p,t,skin,ng,ns,baseline_radius)
    cg=np.sum(ng*gear_base,axis=1);cb=np.sum(ns*body_base,axis=1)
    gear_detail=ng/np.maximum(cg,.25)[:,None]-gear_base
    body_detail=ns/np.maximum(cb,.25)[:,None]-body_base
    # Compare detail in the same broad tangent frame, without transferring
    # the difference between the broad body and gear bends themselves.
    axis=np.cross(body_base,gear_base);c=np.sum(body_base*gear_base,axis=1)
    body_detail=body_detail+np.cross(axis,body_detail)+np.cross(axis,np.cross(axis,body_detail))/np.maximum(1+c,1e-6)[:,None]
    body_detail-=gear_base*np.sum(body_detail*gear_base,axis=1)[:,None]
    residual,shared=remove_shared_bend(gear_detail,body_detail)
    source_gradient=-residual
    raw_height=np.sum((p-foot)*ns,axis=1)
    # Height differences that mostly explain a body-only bend are poor
    # compression observations. Robust weighting lets supported gear slopes
    # determine their profile, while genuine gear-only bulges retain full
    # source-height fidelity. This is a data-derived confidence, not a region.
    body_only=(1-shared[:,None])*body_detail
    ratio=np.linalg.norm(body_only,axis=1)/(np.linalg.norm(gear_detail,axis=1)+1e-4)
    reliability=1/(1+ratio**2)**2
    # The residual slopes live on the gear's intrinsic parameterization, not
    # on potentially shifted or collapsed UV attachment edges.
    height,height_fixed=source_height(p,t,skin,analysis,p,raw_height,source_gradient,height_radius,reliability)
    tangent=(p-foot)-raw_height[:,None]*ns
    tangent=np.einsum('nij,nj->ni',binding['bodyRotation'],tangent)
    rotated_normal=np.einsum('nij,nj->ni',binding['bodyRotation'],ns)
    axis=np.cross(rotated_normal,nt);c=np.sum(rotated_normal*nt,axis=1)
    tangent=tangent+np.cross(axis,tangent)+np.cross(axis,np.cross(axis,tangent))/np.maximum(1+c,1e-6)[:,None]
    tangent-=nt*np.sum(tangent*nt,axis=1)[:,None]
    compatible=(np.sum(ng*ns,axis=1)>.25)&(c>.25)
    supported=skin&np.all(compatible[t],axis=1)
    target_gradient,valid=height_slopes(target_point+tangent,t,height,nt,supported)
    valid&=np.all(((cg>.25)&(cb>.25))[t],axis=1)
    goal=unit(nt-target_gradient);face_goal=ref['faceGoalNormal'].copy();face_goal[valid]=unit(goal[t[valid]].mean(1))
    ref.update(goalNormal=goal,faceGoalNormal=face_goal,validFace=valid,
               legacyUvBodyNormal=ref['bodyNormal'],legacyUvBodyPosition=ref['targetBodyPosition'],
               bodyNormal=nt,targetBodyPosition=target_point,rawTargetBodyNormal=raw_target_normal,rawTargetBodyPosition=raw_target_point,referencePosition=target_point+tangent+height[:,None]*nt,
               sourceGearBaselineNormal=gear_base,sourceBodyBaselineNormal=body_base,
               sourceGearDetail=gear_detail,sourceBodyDetail=body_detail,compressionNormalDetail=residual,
               sharedBodyDetailFraction=shared,compressionHeightReliability=reliability,compressionHeightMm=height,compressionHeightFixed=height_fixed,
               legacySourceRelativeSlope=ref['sourceRelativeSlope'],legacyTargetRelativeSlope=ref['targetRelativeSlope'],
               sourceRelativeSlope=source_gradient,targetRelativeSlope=target_gradient,targetCompressionGradient=target_gradient)
    ref.update(legacyUvSourceBodyNormal=ref['sourceBodyNormal'],sourceBodyNormal=ns,
               legacyUvOffsetHeightMm=ref['sourceBodyHeightMm'],sourceBodyHeightMm=raw_height,
               compressionSourceFace=sf,compressionSourceBary=sb,compressionSourceFoot=foot,
               compressionSourceBodyNormal=ns,compressionTargetFace=tf,compressionTargetBary=tb)
    meta.update(construction='separated',baselineRadiusMm=baseline_radius,heightReferenceRadiusMm=height_radius,
                guidedFaces=int(valid.sum()),unreliableSkinFaces=int((skin&~valid).sum()),
                note='Matching source normal support; subtract only shared detail present in the gear. Reconstructed compression height supplies target position and target gradient. No negative copy of an absent body bend is transferred.')
    meta.update(envelope_report)
    return ref,meta
