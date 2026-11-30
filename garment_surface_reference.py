"""Reference-normal skin fitting from clean bodies and source gear slopes.

No garment identities or anatomical boxes enter either reference construction
or integration. Interior correspondence addresses remain valid; their target
positions may change. Clothing/material joins and open skin joins stay exact.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import minimize
from clean_reference import normals
from garment_geometry import operator
from reference_surface import unit,areas,patches,evaluate


def _legacy_references(mesh,binding,atlas,analysis,source_mode='authored'):
    p=mesh['position'];t=mesh['triangles'];skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    sv=atlas['sourcePosition'];st=atlas['sourceTriangles'];sf=binding['sourceFace'];sb=binding['sourceBary']
    ns=unit(np.einsum('ni,nij->nj',sb,normals(sv,st)[st[sf]]))
    bt=atlas['bodyTriangles'];bf=binding['bodyFace'];bb=binding['bodyBary']
    nt=unit(np.einsum('ni,nij->nj',bb,atlas['targetNormal'][bf]))
    if source_mode=='authored':
        corner=unit(np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourceNormal'][mesh['sourceFace']]))
        ng=np.zeros_like(p);area=areas(p[t])
        for k in range(3):np.add.at(ng,t[skin,k],corner[skin,k]*area[skin,None])
        present=np.linalg.norm(ng,axis=1)>1e-12
        ng[present]=unit(ng[present]);ng[~present]=normals(p,t)[~present]
    elif source_mode=='geometric':ng=normals(p,t)
    else:raise ValueError('Unknown source normal reference')
    # Source and target tangent frames share the existing body twist. The
    # reference normal supplies the actual target surface slope.
    source_edge=atlas['mappedPosition'][bt[bf,1]]-atlas['mappedPosition'][bt[bf,0]]
    us=source_edge-ns*np.sum(source_edge*ns,axis=1)[:,None]
    fallback=unit(np.cross(ns,np.eye(3)[np.argmin(abs(ns),axis=1)]))
    us=np.where((np.linalg.norm(us,axis=1)>1e-9)[:,None],us,fallback);us=unit(us);vs=np.cross(ns,us)
    ut=np.einsum('nij,nj->ni',binding['bodyRotation'],us);ut-=nt*np.sum(ut*nt,axis=1)[:,None]
    fallback=unit(np.cross(nt,np.eye(3)[np.argmin(abs(nt),axis=1)]))
    ut=unit(np.where((np.linalg.norm(ut,axis=1)>1e-9)[:,None],ut,fallback));vt=np.cross(nt,ut)
    es=atlas['mappedPosition'][bt[bf,1:]]-atlas['mappedPosition'][bt[bf,0,None]]
    et=atlas['targetPosition'][bt[bf,1:]]-atlas['targetPosition'][bt[bf,0,None]]
    A=np.stack((np.einsum('nkj,nj->nk',es,us),np.einsum('nkj,nj->nk',es,vs)),axis=1)
    B=np.stack((np.einsum('nkj,nj->nk',et,ut),np.einsum('nkj,nj->nk',et,vt)),axis=1)
    F=B@np.linalg.pinv(A,rcond=1e-5);sigma=np.linalg.svd(F,compute_uv=False)
    cosine=np.sum(ng*ns,axis=1)
    valid=(cosine>.25)&(sigma[:,-1]>.1)&(sigma[:,0]<10)&(np.linalg.det(F)>0)
    g=-np.c_[np.sum(ng*us,axis=1),np.sum(ng*vs,axis=1)]/np.maximum(cosine,.25)[:,None]
    # Slopes are covectors: tangential stretch changes the slope of a retained
    # source height profile. A pure rotation is insufficient for a size change.
    transported=np.einsum('nji,nj->ni',np.linalg.pinv(F,rcond=1e-5),g)
    goal=unit(nt-transported[:,0,None]*ut-transported[:,1,None]*vt)
    valid_face=skin&np.all(valid[t],axis=1)
    face_goal=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))
    face_goal[valid_face]=unit(goal[t[valid_face]].mean(1))
    controls,_=patches(atlas['targetPosition'][bt],atlas['targetNormal'],bt)
    target_body=evaluate(controls,bf,bb)
    offset=p-binding['sourceAnchor'];height=np.sum(offset*ns,axis=1)
    reference_position=target_body+height[:,None]*nt+np.sum(offset*us,axis=1)[:,None]*ut+np.sum(offset*vs,axis=1)[:,None]*vt
    return dict(bodyNormal=nt,sourceBodyNormal=ns,sourceGearNormal=ng,goalNormal=goal,faceGoalNormal=face_goal,validFace=valid_face,sourceRelativeSlope=g,targetRelativeSlope=transported,referencePosition=reference_position,targetBodyPosition=target_body,sourceBodyHeightMm=height),dict(sourceNormalMode=source_mode,skinFaces=int(skin.sum()),guidedFaces=int(valid_face.sum()),unreliableSkinFaces=int((skin&~valid_face).sum()),note='Source gear slopes relative to clean vanilla are carried into clean AF tangent frames with inverse-transpose tangential stretch. Invalid graph slopes are reported, not forced.')


def references(mesh,binding,atlas,analysis,source_mode='authored',construction='separated',baseline_radius=12.,height_radius=6.,target_position=None):
    if construction=='legacy':return _legacy_references(mesh,binding,atlas,analysis,source_mode)
    if construction!='separated':raise ValueError('Unknown reference construction')
    from garment_compression_reference import build
    return build(mesh,binding,atlas,analysis,source_mode,baseline_radius,height_radius,target_position)


def fit(source,current,triangles,analysis,reference,position_radius=10.,smooth_weight=.2,maximum_movement=2.,transition_radius=6.):
    """Integrate reference slopes with a normal-only, screened height solve."""
    if position_radius<=0 or smooth_weight<0 or transition_radius<0 or (maximum_movement is not None and maximum_movement<=0):raise ValueError('Invalid reference-fit lengths')
    p=source;q=current;t=triangles;valid=reference['validFace'];n=reference['bodyNormal'];goal=reference['faceGoalNormal']
    skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    fixed=np.ones(len(p),bool);fixed[np.unique(t[skin])]=False;fixed[np.unique(t[~skin])]=True
    guided=np.zeros(len(p),bool);guided[np.unique(t[valid])]=True;fixed[~guided]=True
    for curve in analysis.get('curves',[]):
        if curve['kind'] in ['material_boundary','open_boundary']:fixed[np.asarray(curve['vertices'],int)]=True
    # Geometric open joins are protected even for minimal/legacy analyses.
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    e,count=np.unique(edges,axis=0,return_counts=True);fixed[np.unique(e[count==1])]=True
    mobility=np.ones(len(p));mobility[fixed]=0
    if transition_radius>0 and fixed.any():
        length=np.maximum(np.linalg.norm(p[e[:,1]]-p[e[:,0]],axis=1),1e-8)
        graph=coo_matrix((np.r_[length,length],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(p),len(p))).tocsr()
        distance=dijkstra(graph,directed=False,indices=np.flatnonzero(fixed),min_only=True)
        u=np.clip(distance/transition_radius,0,1);mobility=u*u*(3-2*u);mobility[fixed]=0
    rows=[];cols=[];values=[];rhs=np.zeros(len(p));area=areas(q[t]);L,mass=operator(p,t)
    for i,j in [(0,1),(1,2),(2,0)]:
        a=t[:,i];b=t[:,j];edge=q[b]-q[a]
        weight=valid*area/np.maximum(np.sum(edge*edge,axis=1),1e-10)
        ai=-np.sum(goal*n[a],axis=1);aj=np.sum(goal*n[b],axis=1);desired=-np.sum(goal*edge,axis=1)
        np.add.at(rhs,a,weight*ai*desired);np.add.at(rhs,b,weight*aj*desired)
        rows.extend([a,b,a,b]);cols.extend([a,b,b,a]);values.extend([weight*ai*ai,weight*aj*aj,weight*ai*aj,weight*ai*aj])
    height_target=np.sum((reference.get('referencePosition',q)-q)*n,axis=1)
    rhs+=mass/position_radius**2*height_target
    Q=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(p),len(p))).tocsr()+diags(mass/position_radius**2)+smooth_weight*L
    free=np.flatnonzero(~fixed);height=np.zeros(len(p))
    optimizer=dict(method='unconstrained',iterations=0)
    if len(free):
        m=mobility[free];D=diags(m)
        H=(D@Q[free][:,free]@D+diags(mass[free]/position_radius**2*(1-m)**2)).tocsc();r=rhs[free]*m
        control=spsolve(H,r)
        if maximum_movement is not None and np.max(abs(control*m))>maximum_movement:
            # The movement limit belongs inside the fit. A single difficult
            # source point must not scale down the correction on the whole skin.
            scale=1/np.sqrt(H.diagonal());B=diags(scale)@H@diags(scale);y=r*scale
            def objective(x):
                gradient=B@x-y
                return .5*float(x@(B@x))-float(y@x),gradient
            limit=maximum_movement/np.maximum(m,1e-12)
            start=np.clip(control,-limit,limit)/scale
            answer=minimize(objective,start,jac=True,method='L-BFGS-B',bounds=list(zip(-limit/scale,limit/scale)),options=dict(maxiter=2000,ftol=1e-13,gtol=1e-8,maxls=40))
            if not answer.success:raise ValueError('Bounded reference fit did not converge: '+answer.message)
            control=answer.x*scale;optimizer=dict(method='bounded-normal-height',iterations=int(answer.nit))
        height[free]=control*m
    correction=height[:,None]*n;cap=1.
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    before=cross(q);result=q.copy();accepted=0.
    for alpha in [cap,cap*.5,cap*.25,cap*.125,0.]:
        v=q+alpha*correction;c=cross(v)
        if np.all(np.sum(c*before,axis=1)>0) and np.all(np.linalg.norm(c,axis=1)>1e-9):result=v;accepted=alpha;break
    def error(v):
        a=np.degrees(np.arccos(np.clip(np.sum(unit(cross(v))*goal,axis=1),-1,1)))[valid]
        return dict(rmsDegrees=float(np.sqrt(np.average(a*a,weights=area[valid]))),p95Degrees=float(np.percentile(a,95))) if len(a) else None
    move=np.linalg.norm(result-q,axis=1)
    assert np.array_equal(result[fixed],q[fixed])
    def height_error(v):
        delta=np.sum((v-reference.get('referencePosition',q))*n,axis=1)[free]
        return float(np.sqrt(np.average(delta*delta,weights=mass[free]))) if len(free) else 0.
    return result,dict(displacement=result-q,movementMm=move,protectedVertex=fixed,height=height*accepted,heightTarget=height_target,mobility=mobility),dict(positionRadiusMm=position_radius,smoothingWeight=smooth_weight,movementCapMm=maximum_movement,transitionRadiusMm=transition_radius,optimizer=optimizer,acceptedFraction=float(accepted),freeInteriorSkinVertices=len(free),maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[free],95)) if len(free) else 0.,normalReferenceErrorBefore=error(q),normalReferenceErrorAfter=error(result),bodyRelativeHeightRmsBeforeMm=height_error(q),bodyRelativeHeightRmsAfterMm=height_error(result),fixedMaximumMovementMm=float(move[fixed].max()) if fixed.any() else 0.,note='Interior target positions are refitted to body/source slope and height references. Clothing and open/material joins remain exact; source UV addresses and fine normal textures are unchanged.')
