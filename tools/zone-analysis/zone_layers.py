"""Source-addressed layer inequalities and complete crossing audit for zone fits."""
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye,vstack
from zone_layer_quadratic import working_quadratic as quadratic
from compare_af_bases import point_triangle
from supported_panel_guide import shell_operator
from reconstruction_layers import witnesses
from mesh_crossings import crossing_pairs
from zone_solve import triangle_frames
from compare_af_bases import closest_surface
from clean_reference import normals as vertex_normals


def build_layer_context(p,t,face_zone,report,skin,limit=8.,native=None):
    """Immutable source measurements, shared only within one outfit/refit."""
    context=dict(position=p,triangles=t,faceZone=face_zone,report=report,skin=np.asarray(skin).copy(),limit=limit,carriers=[])
    if native is not None:
        crossings=crossing_pairs(p[t],p[t],self_faces=t)
        context['sourceCrossingPairs']=crossings;context['native']=native
        context['inheritedNativeRegions']={tuple(sorted(map(int,v))) for v in native[crossings] if v[0]!=v[1]}
    if skin.any() and (~skin).any():
        w=witnesses(p,t,skin,limit)
        if native is not None:
            keep=np.array([tuple(sorted((int(native[a]),int(native[b])))) not in context['inheritedNativeRegions'] for a,b in zip(w['skinFace'],w['clothFace'])],bool)
            context['inheritedSkinWitnessesExcluded']=int((~keep).sum());w={k:v[keep] for k,v in w.items()}
        sf,cf=w['skinFace'],w['clothFace'];source_n=np.cross(p[t[sf,1]]-p[t[sf,0]],p[t[sf,2]]-p[t[sf,0]]);source_n/=np.maximum(np.linalg.norm(source_n,axis=1)[:,None],1e-20)
        sign=np.where(np.sum(source_n*w['normal'],axis=1)>=0,1.,-1.);source_n*=sign[:,None]
        child=np.einsum('ni,nij->nj',w['clothBary'],p[t[cf]]);host=np.einsum('ni,nij->nj',w['skinBary'],p[t[sf]])
        context.update(skinWitnesses=w,skinSign=sign,skinGeometricGap=np.sum((child-host)*source_n,axis=1))
    for relation in report.get('carrierRelations',[]):
        child=np.flatnonzero(face_zone==relation['child']);parent=np.flatnonzero(face_zone==relation['carrier'])
        if not len(child) or not len(parent):continue
        ids=np.unique(t[child]);distance,hit,bary=closest_surface(p[ids],p[t[parent]]);faces=parent[hit];frame=triangle_frames(p[t[faces]]);n=frame[:,:,2];offset=p[ids]-np.einsum('ni,nij->nj',bary,p[t[faces]]);gap=np.sum(offset*n,axis=1);valid=(distance<limit)&(gap>1e-4)&(gap>.5*distance)
        if valid.any():context['carriers'].append((ids[valid],faces[valid],bary[valid],gap[valid]))
    return context


def validate_layer_context(context,p,t,face_zone,report,skin,limit):
    if context['position'] is not p or context['triangles'] is not t or context['report'] is not report or context['limit']!=limit or not np.array_equal(context['faceZone'],face_zone) or not np.array_equal(context['skin'],skin):raise ValueError('Layer context belongs to different source geometry or analysis')


def layer_rows(p,t,q,face_zone,report,skin,limit=8.,cloth=None,finite_hosts=False,include_addresses=False,context=None):
    if context is None:context=build_layer_context(p,t,face_zone,report,skin,limit)
    else:validate_layer_context(context,p,t,face_zone,report,skin,limit)
    rows=[];weights=[];normals=[];bounds=[];kinds=[];addresses=[]
    def append(verts,bary,n,gap,kind,faces):
        if not len(verts):return
        rows.extend(verts);weights.extend(bary);normals.extend(n);bounds.extend(gap);kinds.extend([kind]*len(verts));addresses.extend(faces)
    if skin.any() and (~skin).any():
        w=dict(context['skinWitnesses']);sf=w['skinFace'];cf=w['clothFace']
        if not finite_hosts:
            R=triangle_frames(q[t[sf]])@triangle_frames(p[t[sf]]).transpose(0,2,1)
            n=np.einsum('nij,nj->ni',R,w['normal'])
        if finite_hosts:
            child=np.einsum('ni,nij->nj',w['clothBary'],q[t[cf]]);_,bc=point_triangle(child[:,None],q[t[sf]][:,None])
            # Smooth shading normals are not finite triangle planes. In a
            # curved join they can report penetration on a separated surface.
            sign=context['skinSign'];source_gap=context['skinGeometricGap']
            n=np.cross(q[t[sf,1]]-q[t[sf,0]],q[t[sf,2]]-q[t[sf,0]]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20);n*=sign[:,None]
            valid=(bc[:,0].min(1)>1e-7)&(source_gap>1e-5)
            w['skinBary']=bc[:,0];w['sourceGapMm']=source_gap
            sf,cf,n=sf[valid],cf[valid],n[valid];w={k:v[valid] for k,v in w.items()}
        append(np.c_[t[cf],t[sf]],np.c_[w['clothBary'],-w['skinBary']],n,np.minimum(w['sourceGapMm'],.01),'skin-clothing',np.c_[cf,sf])
    for ids,faces,bary,gap in context['carriers']:
        if finite_hosts:
            _,bc=point_triangle(q[ids,None],q[t[faces]][:,None]);valid=bc[:,0].min(1)>1e-7
            ids,faces,bary,gap=ids[valid],faces[valid],bary[valid],gap[valid]
        n=triangle_frames(q[t[faces]])[:,:,2]
        # Repeat the child vertex to keep the six-corner sparse row layout.
        append(np.c_[np.repeat(ids[:,None],3,axis=1),t[faces]],np.c_[np.tile([1.,0,0],(len(ids),1)),-bary],n,np.minimum(gap,.01),'linked-clothing-layer',np.c_[np.full(len(ids),-1,int),faces])
    if cloth is not None and len(cloth['childFace']):
        if 'inheritedNativeRegions' in context:
            native=context['native'];keep=np.array([tuple(sorted((int(native[a]),int(native[b])))) not in context['inheritedNativeRegions'] for a,b in zip(cloth['childFace'],cloth['hostFace'])],bool)
            cloth={k:v[keep] for k,v in cloth.items()}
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
        append(np.c_[t[cf[overlap]],t[hf[overlap]]],np.c_[cloth['childBary'][overlap],-projected[overlap]],hn[overlap],bound[overlap],'independent-clothing-layer',np.c_[cf[overlap],hf[overlap]])
    if not rows:return None
    vertices=np.asarray(rows,int);bary=np.asarray(weights,float);n=np.asarray(normals,float);gap=np.asarray(bounds,float)
    values=(bary[:,:,None]*n[:,None,:]).reshape(-1);columns=(vertices[:,:,None]*3+np.arange(3)).reshape(-1)
    C=coo_matrix((values,(np.repeat(np.arange(len(gap)),18),columns)),shape=(len(gap),3*len(p))).tocsr()
    return (C,gap,kinds,np.asarray(addresses,int)) if include_addresses else (C,gap,kinds)


def hard_controls(t,face_zone,report,fixed):
    hard=np.array([report['zones'][z]['model'] in ('body-relative','skin') for z in face_zone]);result=np.array(fixed,copy=True);result[np.unique(t[hard])]=True
    return result


def enforce_layers(p,t,q,initial,rotation,fixed,report,graph,tolerance=1e-3,cloth=None,shell_pairs=None,separation=None,repair_vertices=None,clearance_controls=None,soft_controls=None,coupled_shells=False,finite_hosts=False,source_reference_normals=None,context=None):
    skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    frozen=hard_controls(t,graph['faceZone'],report,fixed)
    if clearance_controls is not None:
        frozen=np.asarray(clearance_controls,bool).copy()
        if frozen.shape!=fixed.shape or not np.all(frozen[fixed]):raise ValueError('Clearance controls must retain trusted UV attachments')
        if not np.all(frozen[np.unique(t[skin])]):raise ValueError('Clearance controls must retain skin geometry')
    # Distributed carrier offsets are soft targets, not frozen geometry. The
    # source-addressed layer rows couple both surfaces during clearance repair.
    result=q.copy();history=[];blocked_count=0;blocked_maximum=0.;steps=[];state={};solver_error=None;infeasible_stationary=False
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    reference=cross(q);valid=np.linalg.norm(reference,axis=1)>1e-10
    source_field=source_reference_normals if callable(source_reference_normals) else None
    source_reference=source_field(q) if source_field is not None else source_reference_normals
    source_projection=np.sum(reference*source_reference,axis=1) if source_reference is not None else None
    source_valid=source_projection>1e-12 if source_projection is not None else None
    orientation_active=np.zeros(len(t),bool)
    if context is None:context=build_layer_context(p,t,graph['faceZone'],report,skin)
    else:validate_layer_context(context,p,t,graph['faceZone'],report,skin,8.)
    if 'operator' not in context:context['operator']=shell_operator(p,t)
    K,mass=context['operator'];direction=vertex_normals(q,t)
    if shell_pairs is None:shell_pairs=np.empty((0,2),int)
    if coupled_shells and len(shell_pairs):
        locked=np.any(frozen[shell_pairs],axis=1);frozen[shell_pairs[locked].ravel()]=True
    ids=np.flatnonzero(~frozen);repair=np.intersect1d(ids,np.asarray(repair_vertices if repair_vertices is not None else [],int))
    if len(repair)==len(ids) and not coupled_shells:
        # Three orthonormal directions already release full XYZ motion. A
        # Cartesian basis is the identical correction space and isotropic
        # energy, while avoiding dense rotated 3x3 blocks between neighbours.
        rows=(ids[:,None]*3+np.arange(3)).ravel();B=coo_matrix((np.ones(len(rows)),(rows,np.arange(len(rows)))),shape=(3*len(p),len(rows))).tocsr()
    else:
        helper=np.eye(3)[np.argmin(abs(direction[repair]),axis=1)];u=np.cross(direction[repair],helper);u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-12);v=np.cross(direction[repair],u)
        vertices=np.r_[ids,repair,repair];directions=np.r_[direction[ids],u,v]
        B=coo_matrix((directions.ravel(),((vertices[:,None]*3+np.arange(3)).ravel(),np.repeat(np.arange(len(vertices)),3))),shape=(3*len(p),len(vertices))).tocsr()
    if coupled_shells and len(shell_pairs):
        # Verified two-sided shell samples share fitting translation DOFs.
        # Keep their separate source offsets, UVs, weights and physics owners.
        representative=np.arange(len(p));members={}
        for a,b in shell_pairs:
            if not frozen[a] and not frozen[b]:representative[b]=a;members[int(a)]=[int(a),int(b)]
        groups=np.unique(representative[ids]);tangent=set(representative[repair].tolist());rr=[];cc=[];vv=[];column=0
        for vertex in groups:
            normal=direction[vertex];basis=[normal]
            if vertex in tangent:
                helper=np.eye(3)[np.argmin(abs(normal))];x=np.cross(normal,helper);x/=max(np.linalg.norm(x),1e-12);basis.extend([x,np.cross(normal,x)])
            for vector in basis:
                for member in members.get(int(vertex),[int(vertex)]):
                    rr.extend(member*3+np.arange(3));cc.extend([column]*3);vv.extend(vector)
                column+=1
        B=coo_matrix((vv,(rr,cc)),shape=(3*len(p),column)).tocsr()
    # Separation acts along surface slopes. One normal degree per free vertex
    # retains tangential drape shape and avoids a full XYZ factorization.
    energy=diags(np.maximum(mass,1e-6))+18.**2*K
    if soft_controls is not None:
        penalty=np.zeros(len(p));penalty[np.asarray(soft_controls,int)]=10*max(float(np.median(energy.diagonal())),1e-6)
        energy+=diags(penalty)
    if len(shell_pairs):
        a,b=shell_pairs.T;weight=20*np.minimum(mass[a],mass[b]);L=coo_matrix((np.r_[weight,weight,-weight,-weight],(np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=K.shape).tocsr();energy+=L
    Q=(B.T@kron(energy,eye(3),format='csc')@B).tocsc()
    def rows(current):
        data=layer_rows(p,t,current,graph['faceZone'],report,skin,cloth=cloth,finite_hosts=finite_hosts,context=context)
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
        A=diags(1/authority[used])@A[used];b=deficit[used]/authority[used];row_keys=np.flatnonzero(used)
        if orientation_active.any():
            faces=np.flatnonzero(orientation_active)
            if source_field is not None and hasattr(source_field,'gradient'):
                vertices,gradient=source_field.gradient(result,faces)
            else:
                vertices=t[faces];a=result[vertices[:,1]]-result[vertices[:,0]];c=result[vertices[:,2]]-result[vertices[:,0]]
                expected=source_field(result)[faces] if source_field is not None else source_reference[faces]
                g1=np.cross(c,expected);g2=np.cross(expected,a);gradient=np.stack((-g1-g2,g1,g2),axis=1)
            G=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(faces)),gradient.shape[1]*3),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(faces),3*len(p))).tocsr()@B
            expected=source_field(result) if source_field is not None else source_reference
            projection=np.sum(cross(result)[faces]*expected[faces],axis=1);target=1e-3*source_projection[faces]-projection
            weight=np.sqrt(np.asarray(G.multiply(G).sum(1)).ravel());available=weight>1e-10
            if available.any():
                A=vstack((A,diags(1/weight[available])@G[available]),format='csr');b=np.r_[b,target[available]/weight[available]];row_keys=np.r_[row_keys,C.shape[0]+faces[available]]
        H=Q/max(float(np.median(Q.diagonal())),1e-6)
        try:delta,it,primal,dual=quadratic(H,A,b,tolerance*.25,2000,state,row_keys)
        except ValueError as error:
            solver_error=str(error);break
        correction=np.asarray(B@delta).reshape(-1,3)
        scale=1.;previous_active=int(orientation_active.sum())
        for _ in range(18):
            trial=result+scale*correction;normal=cross(trial)
            from zone_solve import DegenerateCarrierError
            try:trial_reference=source_field(trial) if source_field is not None else source_reference
            except DegenerateCarrierError:
                # Only this trial is invalid. The accepted iterate still has
                # a defined host frame; backtracking must retain that iterate.
                scale*=.5;continue
            source_ok=source_projection is None or np.all(np.sum(normal[source_valid]*trial_reference[source_valid],axis=1)>1e-4*source_projection[source_valid])
            if source_projection is not None:
                blocked_source=source_valid&(np.sum(normal*trial_reference,axis=1)<=1e-4*source_projection);orientation_active|=blocked_source
            if source_ok and np.isfinite(trial).all() and np.all(np.sum(normal[valid]*reference[valid],axis=1)>1e-6*np.sum(reference[valid]**2,axis=1)):break
            scale*=.5
        else:scale=0.
        steps.append(scale)
        if scale==0:
            if int(orientation_active.sum())>previous_active:continue
            break
        result+=scale*correction
        projection=state.get('feasibilityProjection',{})
        if projection.get('status')==2 and not projection.get('applied') and int(orientation_active.sum())==previous_active and np.linalg.norm(scale*correction,axis=1).max(initial=0)<1e-8:
            # An infeasible linear subproblem and unchanged geometry cannot
            # acquire new nonlinear rows by solving that same step again.
            # Return the unresolved candidate to the outer contact strategy.
            infeasible_stationary=True;break
    data=rows(result)
    C,bound,kinds=data;raw_gap=np.asarray(C@initial.ravel());cap=(raw_gap>1e-4)&(np.array(kinds)!='triangle-layer-separation');bound=np.where(cap,np.minimum(bound,raw_gap),bound)
    A=C@B;authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());current=C@result.ravel()
    compatible=(authority<1e-10)&(current>tolerance)&(current<bound);bound[compatible]=current[compatible]
    maximum=float(np.maximum(bound-current,0).max(initial=0))
    return result,dict(accepted=maximum<=tolerance and solver_error is None,constraints=len(bound),maximumDeficitMm=maximum,iterations=len(history),history=history,protectedConflicts=blocked_count,protectedMaximumDeficitMm=blocked_maximum,independentClothingConstraints=kinds.count('independent-clothing-layer'),linkedClothingConstraints=kinds.count('linked-clothing-layer'),stepScales=steps,partialCandidateRetained=True,correctionSpace='surface normals with local tangents at crossings; protected controls fixed',solverError=solver_error,quadraticConverged=state.get('converged'),retainedQuadraticViolation=state.get('retainedViolation'),stationaryInfeasibleSubproblem=infeasible_stationary)


def crossing_audit(p,q,t,native_face):
    original=crossing_pairs(p[t],p[t],self_faces=t);changed=crossing_pairs(q[t],q[t],self_faces=t)
    def keys(pairs):return {tuple(sorted(map(int,row))) for row in native_face[pairs] if row[0]!=row[1]}
    before,after=keys(original),keys(changed);novel=sorted(after-before)
    return dict(sourceCrossingPairs=len(original),targetCrossingPairs=len(changed),novelNativeCrossingPairs=[list(p) for p in novel],novelNativeCrossingPairCount=len(novel),completeAabbSearch=True)
