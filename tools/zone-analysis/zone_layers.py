"""Source-addressed layer inequalities and complete crossing audit for zone fits."""
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye,vstack
from zone_layer_quadratic import quadratic
from compare_af_bases import point_triangle
from supported_panel_guide import shell_operator
from reconstruction_layers import witnesses
from mesh_crossings import crossing_pairs
from zone_solve import triangle_frames
from compare_af_bases import closest_surface
from clean_reference import normals as vertex_normals


def layer_rows(p,t,q,face_zone,report,skin,limit=8.,cloth=None):
    rows=[];weights=[];normals=[];bounds=[];kinds=[]
    def append(verts,bary,n,gap,kind):
        if not len(verts):return
        rows.extend(verts);weights.extend(bary);normals.extend(n);bounds.extend(gap);kinds.extend([kind]*len(verts))
    if skin.any() and (~skin).any():
        w=witnesses(p,t,skin,limit);sf=w['skinFace'];cf=w['clothFace']
        R=triangle_frames(q[t[sf]])@triangle_frames(p[t[sf]]).transpose(0,2,1)
        n=np.einsum('nij,nj->ni',R,w['normal'])
        append(np.c_[t[cf],t[sf]],np.c_[w['clothBary'],-w['skinBary']],n,np.minimum(w['sourceGapMm'],.01),'skin-clothing')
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
        append(np.c_[np.repeat(ids[:,None],3,axis=1),t[faces]],np.c_[np.tile([1.,0,0],(len(ids),1)),-bary],n,np.minimum(gap,.01),'linked-clothing-layer')
    if cloth is not None and len(cloth['childFace']):
        cf,hf=cloth['childFace'],cloth['hostFace'];hn=np.cross(q[t[hf,1]]-q[t[hf,0]],q[t[hf,2]]-q[t[hf,0]])
        hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1e-12);hn*=cloth['sign'][:,None]
        child=np.einsum('ni,nij->nj',cloth['childBary'],q[t[cf]])
        _,projected=point_triangle(child[:,None],q[t[hf]][:,None]);projected=projected[:,0]
        # Outside a finite host triangle, its infinite plane does not establish
        # penetration. Edge crossings are covered by actual triangle checks.
        overlap=projected.min(1)>1e-7
        # A separately supported layer needs source order, not a hard minimum
        # air gap. Rest spacing remains a shape prior; ten microns only keeps
        # the numerical collision tolerance from accepting coincidence.
        bound=np.minimum(cloth['sourceGapMm'],.01)
        append(np.c_[t[cf[overlap]],t[hf[overlap]]],np.c_[cloth['childBary'][overlap],-projected[overlap]],hn[overlap],bound[overlap],'independent-clothing-layer')
    if not rows:return None
    vertices=np.asarray(rows,int);bary=np.asarray(weights,float);n=np.asarray(normals,float);gap=np.asarray(bounds,float)
    values=(bary[:,:,None]*n[:,None,:]).reshape(-1);columns=(vertices[:,:,None]*3+np.arange(3)).reshape(-1)
    C=coo_matrix((values,(np.repeat(np.arange(len(gap)),18),columns)),shape=(len(gap),3*len(p))).tocsr()
    return C,gap,kinds


def hard_controls(t,face_zone,report,fixed):
    hard=np.array([report['zones'][z]['model'] in ('body-relative','skin') for z in face_zone]);result=np.array(fixed,copy=True);result[np.unique(t[hard])]=True
    return result


def enforce_layers(p,t,q,initial,rotation,fixed,report,graph,tolerance=1e-3,cloth=None,shell_pairs=None,separation=None,repair_vertices=None):
    skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    frozen=hard_controls(t,graph['faceZone'],report,fixed)
    # Distributed carrier offsets are soft targets, not frozen geometry. The
    # source-addressed layer rows couple both surfaces during clearance repair.
    result=q.copy();history=[];blocked_count=0;blocked_maximum=0.;steps=[];state={};solver_error=None
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    reference=cross(q);valid=np.linalg.norm(reference,axis=1)>1e-10
    K,mass=shell_operator(p,t);direction=vertex_normals(q,t)
    if shell_pairs is None:shell_pairs=np.empty((0,2),int)
    ids=np.flatnonzero(~frozen);repair=np.intersect1d(ids,np.asarray(repair_vertices if repair_vertices is not None else [],int))
    helper=np.eye(3)[np.argmin(abs(direction[repair]),axis=1)];u=np.cross(direction[repair],helper);u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-12);v=np.cross(direction[repair],u)
    vertices=np.r_[ids,repair,repair];directions=np.r_[direction[ids],u,v]
    B=coo_matrix((directions.ravel(),((vertices[:,None]*3+np.arange(3)).ravel(),np.repeat(np.arange(len(vertices)),3))),shape=(3*len(p),len(vertices))).tocsr()
    # Separation acts along surface slopes. One normal degree per free vertex
    # retains tangential drape shape and avoids a full XYZ factorization.
    energy=diags(np.maximum(mass,1e-6))+18.**2*K
    if len(shell_pairs):
        a,b=shell_pairs.T;weight=20*np.minimum(mass[a],mass[b]);L=coo_matrix((np.r_[weight,weight,-weight,-weight],(np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=K.shape).tocsr();energy+=L
    Q=(B.T@kron(energy,eye(3),format='csc')@B).tocsc()
    def rows(current):
        data=layer_rows(p,t,current,graph['faceZone'],report,skin,cloth=cloth)
        if separation is None:return data
        E,eb=separation
        if data is None:return E,eb.copy(),['triangle-layer-separation']*len(eb)
        C,b,kinds=data;return vstack([C,E],format='csr'),np.r_[b,eb],kinds+['triangle-layer-separation']*len(eb)
    for iteration in range(8):
        data=rows(result)
        if data is None:return result,dict(constraints=0,maximumDeficitMm=0.,iterations=0)
        C,bound,kinds=data;raw_gap=np.asarray(C@initial.ravel());cap=(raw_gap>1e-4)&(np.array(kinds)!='triangle-layer-separation');bound=np.where(cap,np.minimum(bound,raw_gap),bound)
        C.eliminate_zeros()
        pattern=(C.shape,C.indptr.tobytes(),C.indices.tobytes())
        if state.get('pattern')!=pattern:state.clear();state['pattern']=pattern
        A=C@B;authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());used=authority>1e-10
        current=C@result.ravel()
        compatible=(~used)&(current>tolerance)&(current<bound)
        # Fully hard, positively separated joins use their fitted rest spacing.
        # This cannot excuse a penetration or change a movable layer target.
        bound[compatible]=current[compatible]
        deficit=bound-current;maximum=float(np.maximum(deficit,0).max(initial=0));history.append(maximum)
        if maximum<=tolerance:return result,dict(accepted=True,constraints=len(bound),maximumDeficitMm=maximum,iterations=iteration,history=history,skinAndClothConstraints=True,linkedClothingConstraints=kinds.count('linked-clothing-layer'),independentClothingConstraints=kinds.count('independent-clothing-layer'),stepScales=steps)
        blocked=~used&(deficit>tolerance)
        blocked_count=int(blocked.sum());blocked_maximum=float(deficit[blocked].max(initial=0))
        # A protected conflict declines acceptance, but must not suppress
        # independent repairs on the rest of the garment.
        if not np.any(used&(deficit>tolerance)):break
        A=diags(1/authority[used])@A[used];b=deficit[used]/authority[used]
        H=Q/max(float(np.median(Q.diagonal())),1e-6)
        try:delta,it,primal,dual=quadratic(H,A,b,tolerance*.25,2000,state,np.flatnonzero(used))
        except ValueError as error:
            solver_error=str(error);break
        correction=np.asarray(B@delta).reshape(-1,3)
        scale=1.
        for _ in range(18):
            trial=result+scale*correction;normal=cross(trial)
            if np.isfinite(trial).all() and np.all(np.sum(normal[valid]*reference[valid],axis=1)>1e-6*np.sum(reference[valid]**2,axis=1)):break
            scale*=.5
        else:scale=0.
        steps.append(scale)
        if scale==0:break
        result+=scale*correction
    data=rows(result)
    C,bound,kinds=data;raw_gap=np.asarray(C@initial.ravel());cap=(raw_gap>1e-4)&(np.array(kinds)!='triangle-layer-separation');bound=np.where(cap,np.minimum(bound,raw_gap),bound)
    A=C@B;authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());current=C@result.ravel()
    compatible=(authority<1e-10)&(current>tolerance)&(current<bound);bound[compatible]=current[compatible]
    maximum=float(np.maximum(bound-current,0).max(initial=0))
    return result,dict(accepted=maximum<=tolerance and solver_error is None,constraints=len(bound),maximumDeficitMm=maximum,iterations=len(history),history=history,protectedConflicts=blocked_count,protectedMaximumDeficitMm=blocked_maximum,independentClothingConstraints=kinds.count('independent-clothing-layer'),linkedClothingConstraints=kinds.count('linked-clothing-layer'),stepScales=steps,partialCandidateRetained=True,correctionSpace='surface normals with local tangents at crossings; protected controls fixed',solverError=solver_error,quadraticConverged=state.get('converged'),retainedQuadraticViolation=state.get('retainedViolation'))


def crossing_audit(p,q,t,native_face):
    original=crossing_pairs(p[t],p[t],self_faces=t);changed=crossing_pairs(q[t],q[t],self_faces=t)
    def keys(pairs):return {tuple(sorted(map(int,row))) for row in native_face[pairs] if row[0]!=row[1]}
    before,after=keys(original),keys(changed);novel=sorted(after-before)
    return dict(sourceCrossingPairs=len(original),targetCrossingPairs=len(changed),novelNativeCrossingPairs=[list(p) for p in novel],novelNativeCrossingPairCount=len(novel),completeAabbSearch=True)
