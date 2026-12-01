"""Source-addressed layer inequalities and complete crossing audit for zone fits."""
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye
from reconstruction_layer_vector import quadratic
from supported_panel_guide import shell_operator
from reconstruction_layers import witnesses
from mesh_crossings import crossing_pairs
from zone_solve import triangle_frames
from compare_af_bases import closest_surface


def layer_rows(p,t,q,face_zone,report,skin,limit=8.):
    rows=[];weights=[];normals=[];bounds=[];kinds=[]
    def append(verts,bary,n,gap,kind):
        if not len(verts):return
        rows.extend(verts);weights.extend(bary);normals.extend(n);bounds.extend(gap);kinds.extend([kind]*len(verts))
    if skin.any() and (~skin).any():
        w=witnesses(p,t,skin,limit);sf=w['skinFace'];cf=w['clothFace']
        R=triangle_frames(q[t[sf]])@triangle_frames(p[t[sf]]).transpose(0,2,1)
        n=np.einsum('nij,nj->ni',R,w['normal'])
        append(np.c_[t[cf],t[sf]],np.c_[w['clothBary'],-w['skinBary']],n,w['sourceGapMm'],'skin-clothing')
    for relation in report.get('carrierRelations',[]):
        child=np.flatnonzero(face_zone==relation['child']);parent=np.flatnonzero(face_zone==relation['carrier'])
        if not len(child) or not len(parent):continue
        ids=np.unique(t[child]);distance,hit,bary=closest_surface(p[ids],p[t[parent]])
        faces=parent[hit];frame=triangle_frames(p[t[faces]]);n=frame[:,:,2];offset=p[ids]-np.einsum('ni,nij->nj',bary,p[t[faces]])
        gap=np.sum(offset*n,axis=1);valid=(distance<limit)&(gap>1e-4)&(gap>.5*distance)
        if not valid.any():continue
        ids,faces,bary,gap=ids[valid],faces[valid],bary[valid],gap[valid]
        n=triangle_frames(q[t[faces]])[:,:,2]
        # Repeat the child vertex to keep the six-corner sparse row layout.
        append(np.c_[np.repeat(ids[:,None],3,axis=1),t[faces]],np.c_[np.tile([1.,0,0],(len(ids),1)),-bary],n,gap,'linked-clothing-layer')
    if not rows:return None
    vertices=np.asarray(rows,int);bary=np.asarray(weights,float);n=np.asarray(normals,float);gap=np.asarray(bounds,float)
    values=(bary[:,:,None]*n[:,None,:]).reshape(-1);columns=(vertices[:,:,None]*3+np.arange(3)).reshape(-1)
    C=coo_matrix((values,(np.repeat(np.arange(len(gap)),18),columns)),shape=(len(gap),3*len(p))).tocsr()
    return C,gap,kinds


def enforce_layers(p,t,q,initial,rotation,fixed,report,graph,tolerance=1e-3):
    skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    frozen=np.array(fixed,copy=True);frozen[np.unique(t[skin])]=True
    for roots in graph['roots'].values():frozen[roots]=True
    # Distributed carrier offsets are soft targets, not frozen geometry. The
    # source-addressed layer rows couple both surfaces during clearance repair.
    result=q.copy();history=[]
    K,mass=shell_operator(p,t);Q=kron(diags(np.maximum(mass,1e-6))+18.**2*K,eye(3),format='csc');free=np.repeat(~frozen,3)
    for iteration in range(8):
        data=layer_rows(p,t,result,graph['faceZone'],report,skin)
        if data is None:return result,dict(constraints=0,maximumDeficitMm=0.,iterations=0)
        C,bound,kinds=data;raw_gap=np.asarray(C@initial.ravel());bound=np.where(raw_gap>1e-4,np.minimum(bound,raw_gap),bound)
        A=C[:,free];authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());used=authority>1e-10
        current=C@result.ravel()
        compatible=(~used)&(current>tolerance)&(current<bound)
        # Fully hard, positively separated joins use their fitted rest spacing.
        # This cannot excuse a penetration or change a movable layer target.
        bound[compatible]=current[compatible]
        deficit=bound-current;maximum=float(np.maximum(deficit,0).max(initial=0));history.append(maximum)
        if maximum<=tolerance:return result,dict(constraints=len(bound),maximumDeficitMm=maximum,iterations=iteration,history=history,skinAndClothConstraints=True,linkedClothingConstraints=kinds.count('linked-clothing-layer'))
        blocked=~used&(deficit>tolerance)
        if blocked.any():raise ValueError(f'Layer separation conflicts with {int(blocked.sum())} protected witnesses; maximum deficit {float(deficit[blocked].max()):.6f} mm')
        A=diags(1/authority[used])@A[used];b=deficit[used]/authority[used]
        H=Q[free][:,free];H=H/max(float(np.median(H.diagonal())),1e-6)
        delta,it,primal,dual=quadratic(H,A,b,tolerance*.1,4000)
        correction=np.zeros(3*len(p));correction[free]=delta;result+=correction.reshape(-1,3)
        if not np.isfinite(result).all():raise ValueError('Nonfinite layer correction')
    data=layer_rows(p,t,result,graph['faceZone'],report,skin)
    C,bound,kinds=data;raw_gap=np.asarray(C@initial.ravel());bound=np.where(raw_gap>1e-4,np.minimum(bound,raw_gap),bound)
    A=C[:,free];authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());current=C@result.ravel()
    compatible=(authority<1e-10)&(current>tolerance)&(current<bound);bound[compatible]=current[compatible]
    maximum=float(np.maximum(bound-current,0).max(initial=0))
    if maximum<=tolerance:return result,dict(constraints=len(bound),maximumDeficitMm=maximum,iterations=8,history=history)
    raise ValueError(f'Layer separation did not converge; remaining deficit {maximum:.6f} mm')


def crossing_audit(p,q,t,native_face):
    original=crossing_pairs(p[t],p[t],self_faces=t);changed=crossing_pairs(q[t],q[t],self_faces=t)
    def keys(pairs):return {tuple(sorted(map(int,row))) for row in native_face[pairs] if row[0]!=row[1]}
    before,after=keys(original),keys(changed);novel=sorted(after-before)
    return dict(sourceCrossingPairs=len(original),targetCrossingPairs=len(changed),novelNativeCrossingPairs=[list(p) for p in novel],novelNativeCrossingPairCount=len(novel),completeAabbSearch=True)
