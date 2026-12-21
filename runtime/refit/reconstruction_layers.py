"""Couple normal reconstruction layers using source-addressed clearance witnesses.

All dimensions are mm. Material skin selection comes from garment analysis.
No anatomical regions or garment identities are used here.
"""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree
from compare_af_bases import closest_surface
from clean_reference import normals
from garment_geometry import operator
from reference_surface import unit, areas


def samples(triangles):
    """Unique corners/edges and every face centre, with triangle addresses."""
    count=len(triangles)
    _,first=np.unique(triangles.ravel(),return_index=True)
    vf=first//3;vb=np.eye(3)[first%3]
    edges=np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    _,first=np.unique(edges,axis=0,return_index=True)
    ef=first//3;eb=np.array([[.5,.5,0],[0,.5,.5],[.5,0,.5]])[first%3]
    return np.r_[vf,ef,np.arange(count)],np.r_[vb,eb,np.full((count,3),1/3)]


def shared_join_samples(triangles, skin_face):
    """Classify points on topological skin/cloth joins, using identity only.

    A shared vertex/edge is a zero-thickness attachment, not a layer sample.
    Distinct sheets with coincident positions must remain distinct. Faces whose
    corners happen to be seam vertices still have ordinary interior samples.
    """
    triangles=np.asarray(triangles);skin=np.asarray(skin_face,bool)
    size=int(triangles.max())+1
    shared_vertex=np.zeros(size,bool)
    shared_vertex[np.intersect1d(triangles[skin],triangles[~skin])]=True
    def edge_keys(t):
        edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        return edges[:,0].astype(np.int64)*size+edges[:,1]
    shared_edge=np.intersect1d(edge_keys(triangles[skin]),edge_keys(triangles[~skin]))
    def on_join(faces,bary):
        vertex=triangles[faces];active=abs(bary)>1e-12;count=active.sum(1)
        lo=np.min(np.where(active,vertex,size),axis=1)
        hi=np.max(np.where(active,vertex,-1),axis=1)
        corner=(count==1)&shared_vertex[np.minimum(lo,size-1)]
        edge=(count==2)&np.isin(lo.astype(np.int64)*size+hi,shared_edge)
        return corner|edge
    return on_join


def witnesses(flat, triangles, skin_face, gap_limit):
    """Bidirectional source sampling; never rebind the layer addresses to refit geometry."""
    skin=np.asarray(skin_face,bool)
    on_join=shared_join_samples(triangles,skin)
    side_vertices=[]
    for mask in [skin,~skin]:
        vertices=np.unique(triangles[mask])
        side_vertices.append(vertices)
    # Layer ordering uses the skin's outward direction. Cloth can contain
    # opposing coincident faces whose vertex normals cancel; its normals
    # were never consumed here and must not be required for sampling.
    vertices,inverse=np.unique(triangles[skin],return_inverse=True)
    skin_normals=np.zeros_like(flat);skin_normals[vertices]=normals(flat[vertices],inverse.reshape(-1,3))
    records=[]
    for reverse in [False,True]:
        query_faces=np.flatnonzero(skin if reverse else ~skin)
        target_faces=np.flatnonzero(~skin if reverse else skin)
        # A triangle is within max-edge distance of its vertices. This cull
        # cannot discard a query whose true surface distance is gap_limit.
        target=flat[triangles[target_faces]]
        max_edge=np.linalg.norm(target-np.roll(target,1,axis=1),axis=2).max()
        faces,bary=samples(triangles[query_faces]);faces=query_faces[faces]
        q=np.einsum('ni,nij->nj',bary,flat[triangles[faces]])
        # Identity-based sampling retains coincident opposing sheets.
        d,_=cKDTree(flat[side_vertices[1 if reverse else 0]]).query(q)
        keep=d <= gap_limit+max_edge+1e-7
        faces,bary,q=faces[keep],bary[keep],q[keep]
        distance,hit,bc=closest_surface(q,target)
        hit=target_faces[hit]
        if reverse:
            sf,sb,cf,cb=faces,bary,hit,bc
        else:
            sf,sb,cf,cb=hit,bc,faces,bary
        n=unit(np.einsum('ni,nij->nj',sb,skin_normals[triangles[sf]]))
        delta=np.einsum('ni,nij->nj',cb,flat[triangles[cf]])-np.einsum('ni,nij->nj',sb,flat[triangles[sf]])
        gap=np.sum(delta*n,axis=1)
        # A nearby point-to-join projection measures curvature along a joined
        # surface. It must not impose artificial thickness at the attachment.
        join=on_join(sf,sb)|on_join(cf,cb)
        # Sideways nearest-edge relationships do not establish layer ordering.
        keep=(distance<=gap_limit)&(gap>1e-5)&(gap>=.5*distance)&~join
        records.append(dict(skinFace=sf[keep],skinBary=sb[keep],clothFace=cf[keep],clothBary=cb[keep],normal=n[keep],sourceGapMm=gap[keep]))
        print('source layer witnesses', 'skin-to-cloth' if reverse else 'cloth-to-skin',int(keep.sum()),flush=True)
        print('shared-join comparisons excluded',int(join.sum()),flush=True)
    return {key:np.concatenate([r[key] for r in records]) for key in records[0]}


def gaps(position,triangles,w):
    c=np.einsum('ni,nij->nj',w['clothBary'],position[triangles[w['clothFace']]])
    s=np.einsum('ni,nij->nj',w['skinBary'],position[triangles[w['skinFace']]])
    return np.sum((c-s)*w['normal'],axis=1)


def fixed_join_clearance(w,baseline,triangles,fixed,tolerance=1e-4):
    """An immutable, separated curved join defines its own compatible gap.

    Linear split geometry cannot demand that an already fixed curved seam be
    widened. Only witnesses entirely on hard controls may use that baseline;
    nonpositive baseline gaps and every movable witness retain the source rule.
    """
    vertices=np.c_[triangles[w['skinFace']],triangles[w['clothFace']]]
    bary=np.c_[w['skinBary'],w['clothBary']]
    hard=np.all(fixed[vertices]|(abs(bary)<1e-12),axis=1)
    gap=gaps(baseline,triangles,w);adjust=hard&(gap>tolerance)&(gap<w['sourceGapMm'])
    result=dict(w);result['authoredSourceGapMm']=w['sourceGapMm'].copy();result['sourceGapMm']=w['sourceGapMm'].copy();result['sourceGapMm'][adjust]=gap[adjust]
    return result,dict(compatibleFixedJoinWitnesses=int(adjust.sum()),maximumFixedJoinGapAdjustmentMm=float((w['sourceGapMm']-result['sourceGapMm']).max()) if len(gap) else 0.,rule='Only fully hard, positively separated reconstructed joins use their scaffold gap. Movable witnesses and overlapping joins retain the original source clearance.')


def scaffold_clearance(w,baseline,triangles,tolerance=1e-4):
    """Use the reconstructed rest surfaces for compatible positive spacing.

    Linear source gaps can contradict fixed curved joins through neighboring
    movable samples too. A positively separated scaffold is a feasible rest
    state; its smaller spacing is authoritative. Existing scaffold overlaps
    still require the original positive source clearance to be restored.
    """
    gap=gaps(baseline,triangles,w);adjust=(gap>tolerance)&(gap<w['sourceGapMm'])
    result=dict(w);result['authoredSourceGapMm']=w['sourceGapMm'].copy();result['scaffoldSourceGapMm']=gap;result['sourceGapMm']=w['sourceGapMm'].copy();result['sourceGapMm'][adjust]=gap[adjust]
    return result,dict(compatibleScaffoldWitnesses=int(adjust.sum()),maximumScaffoldGapAdjustmentMm=float((w['sourceGapMm']-result['sourceGapMm']).max()) if len(gap) else 0.,rule='Positive reconstructed rest spacing bounds the linear-source clearance target. Scaffold overlaps retain the original positive source target; no penetration or orientation guard is disabled.')


def compatible_rim_controls(reference,analysis,fixed,w,spacing=None,tolerance=1e-4):
    """Inferred open-rim samples may yield to proven source layer conflicts.

    Native knots, explicit controls, material seams and source joins stay hard.
    Spacing-connected rim copies adjust together in the existing coupled solve.
    """
    empty=dict(releasedVertices=[],curves=[])
    if 'reconstructionExplicitProtectedVertices' not in analysis:return fixed,empty
    p,t=reference['position'],reference['triangles'];native=set(map(int,reference.get('sourceNativeVertex',analysis.get('nativeVertices',[]))))
    forbidden=native|set(map(int,analysis['reconstructionExplicitProtectedVertices']))
    for curve in analysis.get('curves',[]):
        if curve['kind']!='open_boundary':forbidden.update(curve['vertices'])
    curves=[set(map(int,c['vertices']))-forbidden for c in analysis.get('curves',[]) if c['kind']=='open_boundary' and set(c['roles'])<=set(['skin','cloth'])]
    owners={}
    for i,curve in enumerate(curves):
        for vertex in curve:owners.setdefault(vertex,set()).add(i)
    vertices=np.c_[t[w['skinFace']],t[w['clothFace']]];bary=np.c_[w['skinBary'],w['clothBary']]
    hard=np.all(fixed[vertices]|(abs(bary)<1e-12),axis=1);bad=hard&(w['sourceGapMm']-gaps(p,t,w)>tolerance)
    seeds=set(map(int,vertices[bad][abs(bary[bad])>1e-12]));selected=set().union(*(owners.get(v,set()) for v in seeds)) if seeds else set()
    if not selected:return fixed,empty
    adjacent={}
    if spacing is not None:
        for row,weights in zip(spacing['vertices'],spacing['weights']):
            ids=set(map(int,row[abs(weights)>1e-12]))
            for v in ids:adjacent.setdefault(v,set()).update(ids)
    released=set();pending=list(selected);visited=set()
    while pending:
        i=pending.pop()
        if i in visited:continue
        visited.add(i);released.update(curves[i])
        for v in curves[i]:
            for other in adjacent.get(v,set())|{v}:pending.extend(owners.get(other,set())-visited)
    result=fixed.copy();ids=np.asarray(sorted(released),int);result[ids]=False
    if any(v in forbidden for v in released):raise ValueError('Rim compatibility attempted to release a measured control')
    return result,dict(releasedVertices=ids.tolist(),curves=sorted(visited),conflictingWitnesses=int(bad.sum()),nativeKnotsRetained=True,explicitControlsRetained=True,physicalJoinConstraintsRetained=True)


def constrain(flat, triangles, candidate, skin_face, fixed, directions,
              gap_limit=8., smoothing_mm=3., cloth_fidelity=8., tolerance=1e-4,
              maximum_iterations=6000, witness_data=None,spacing=None):
    """Minimum-change joint height solve with hard source-layer inequalities.

    Hidden skin and visible clothing both participate. Clothing has stronger
    fidelity; no absolute outward lift or global envelope smoothing is applied.
    ADMM solves the sparse convex quadratic with exact fixed-vertex elimination.
    """
    w=witnesses(flat,triangles,skin_face,gap_limit) if witness_data is None else witness_data
    if not len(w['sourceGapMm']):
        return candidate.copy(),w,dict(constraints=0,iterations=0,maximumClearanceDeficitMm=0.)
    count=len(candidate);m=len(w['sourceGapMm']);row=np.repeat(np.arange(m),6)
    vertex=np.c_[triangles[w['clothFace']],triangles[w['skinFace']]]
    bary=np.c_[w['clothBary'],-w['skinBary']]
    values=bary*np.einsum('nkj,nj->nk',directions[vertex],w['normal'])
    C=coo_matrix((values.ravel(),(row,vertex.ravel())),shape=(m,count)).tocsr()
    deficit=w['sourceGapMm']-gaps(candidate,triangles,w)
    if spacing is not None and len(spacing['vertices']):
        from garment_boundary_spacing import height_rows
        A,r=height_rows(spacing,candidate,directions);C=vstack((C,A,-A),format='csr');deficit=np.r_[deficit,r-.001,-r-.001]
    free=~np.asarray(fixed,bool)
    C=C[:,free];C.eliminate_zeros()
    immovable=np.asarray(abs(C).sum(1)).ravel()<1e-10
    if np.any(immovable&(deficit>tolerance)):
        raise ValueError('Source layer constraints conflict with fixed reconstruction controls: '+str(int((immovable&(deficit>tolerance)).sum())))
    if deficit.max()<=tolerance:
        return candidate.copy(),w,dict(constraints=m,iterations=0,maximumClearanceDeficitMm=float(max(0,deficit.max())))
    # Near a fixed native corner, a witness may have only a tiny free
    # barycentric coefficient. Normalize that authority rather than accepting
    # an apparently small residual which still violates the physical gap.
    used=~immovable
    C=C[used];deficit=deficit[used]
    row_norm=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel())
    C=diags(1/row_norm)@C;deficit=deficit/row_norm
    from layer_acceleration import infeasible
    if witness_data is not None and infeasible(C,deficit,tolerance):
        raise ValueError("Infeasible height constraints")
    rows_count=len(deficit)
    L,mass=operator(flat,triangles)
    skin_vertex=np.zeros(count,bool);skin_vertex[np.unique(triangles[skin_face])]=True
    fidelity=np.where(skin_vertex,1.,cloth_fidelity)
    Q=(diags(mass*fidelity)+smoothing_mm**2*L)[free][:,free].tocsc()
    # Fixed points are zero corrections, so no omitted RHS terms exist.
    scale=max(float(np.median(Q.diagonal())),1e-6)
    Q=Q/scale;rho=2.
    CtC=C.T@C
    solve=factorized((Q+rho*CtC).tocsc())
    x=np.zeros(int(free.sum()));z=np.maximum(np.zeros(rows_count),deficit);dual=np.zeros(rows_count)
    for iteration in range(1,maximum_iterations+1):
        x=solve(rho*(C.T@(z-dual)))
        ax=C@x;previous=z;z=np.maximum(ax+dual,deficit);dual+=ax-z
        primal=float(np.max(abs(ax-z)));dual_error=float(np.max(abs(rho*(C.T@(z-previous)))))
        if iteration%100==0:print('coupled layers',iteration,'primal',round(primal,7),'dual',round(dual_error,7),flush=True)
        if primal<tolerance and dual_error<tolerance:break
        if iteration%50==0:
            new_rho=rho
            if primal>5*dual_error:new_rho=min(rho*2,1024.)
            elif dual_error>5*primal:new_rho=max(rho/2,1/1024.)
            if new_rho!=rho:
                dual*=rho/new_rho;rho=new_rho
                solve=factorized((Q+rho*CtC).tocsc())
    else:raise ValueError('Coupled reconstruction did not converge: '+str((primal,dual_error)))
    correction=np.zeros(count);correction[free]=x
    result=candidate+correction[:,None]*directions
    remaining=w['sourceGapMm']-gaps(result,triangles,w)
    if remaining.max()>2*tolerance:raise ValueError('Source clearance validation failed')
    return result,w,dict(constraints=m,iterations=iteration,primalResidualMm=primal,dualResidual=dual_error,
                         maximumClearanceDeficitMm=float(max(0,remaining.max())),
                         minimumGapMm=float(gaps(result,triangles,w).min()),
                         gapLimitMm=gap_limit,smoothingMm=smoothing_mm,clothFidelity=cloth_fidelity)


def newly_collapsed_faces(reference,result,triangles):
    """Reject new collapses without rejecting an unchanged tiny native face."""
    before=areas(reference[triangles]);after=areas(result[triangles])
    return (after<=0)|((after<1e-9)&((before>=1e-9)|(after<before*1e-4)))


def retain_source_contacts(flat, t, candidate, spacing, witnesses, tolerance, panel=None, fixed=None):
    """Retract generated curvature only where the original constraints require it.

    All witnesses and seam offsets were measured on flat. Retaining an entire
    violated stencil there is feasible by construction. Repeat for neighboring
    stencils touched by the change and include any triangle that would fold.
    """
    if not np.isfinite(candidate).all():
        raise ValueError('Nonfinite reconstruction')
    result = candidate.copy()
    def cross(p):
        a,b,c=p[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    initial=cross(flat) if witnesses is None and fixed is None else cross(candidate)
    area2=np.einsum('ij,ij->i',initial,initial)
    pinned=np.zeros(len(flat),bool)
    if fixed is not None:
        # The generated profile or shared scaffold may have displaced
        # knots before labeling them fixed. Anchor to the actual native
        # measurements before restoring neighboring contact offsets.
        pinned[fixed]=True
        result[fixed]=flat[fixed]
    while True:
        touched=np.zeros(len(flat),bool)
        if witnesses is not None:
            bad=witnesses['sourceGapMm']-gaps(result,t,witnesses)>tolerance
            touched[t[witnesses['skinFace'][bad]]]=True
            touched[t[witnesses['clothFace'][bad]]]=True
        if spacing is not None:
            ids=spacing['vertices']
            delta=np.einsum('ni,nij->nj',spacing['weights'],result[ids])-spacing['offset']
            touched[ids[np.linalg.norm(delta,axis=1)>.002]]=True
        touched[t[np.einsum('ij,ij->i',initial,cross(result))<=.05*area2]]=True
        if not touched.any():
            break
        if not (touched & ~pinned).any():
            raise ValueError('Native source contact conflicts with orientation or spacing')
        pinned |= touched
        result[touched]=flat[touched]
    if panel is not None:
        panel.base[pinned]=result[pinned]
    return result, int(np.any(result!=candidate,axis=1).sum())


def restore_fraction(flat, t, before, w, spacing, measured, tolerance):
    """Retract normal relief locally along the path to the native surface."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, vstack
    from garment_boundary_spacing import vector_rows
    d=flat-before
    n=len(d)
    vt=np.c_[t[w['clothFace']],t[w['skinFace']]]
    wt=np.c_[w['clothBary'],-w['skinBary']]
    values=wt*np.einsum('ijk,ik->ij',d[vt],w['normal'])
    C=coo_matrix((values.ravel(),(np.repeat(np.arange(len(vt)),6),vt.ravel())),shape=(len(vt),n)).tocsr()
    b=w['sourceGapMm']-gaps(before,t,w)-.25*tolerance
    if spacing is not None and len(spacing['vertices']):
        A,r=vector_rows(spacing,before)
        D=coo_matrix((d.ravel(),(np.arange(3*n),np.repeat(np.arange(n),3))),shape=(3*n,n))
        A=A@D
        C=vstack((C,A,-A),format='csr')
        b=np.r_[b,r-.001,-r-.001]
    C.eliminate_zeros()
    lower=np.zeros(n)
    upper=np.ones(n)
    upper[measured]=0.
    def cross(v):
        a,b,c=v[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    reference=cross(before)
    original=cross(flat)
    area=np.sum(original**2,axis=1)
    for _ in range(12):
        ans=linprog(.001+np.linalg.norm(d,axis=1),-C,-b,bounds=np.c_[lower,upper],
                    method='highs',options={'time_limit':4.})
        if not ans.success or (C@ans.x<b-1e-6).any():
            return None
        x=before+d*ans.x[:,None]
        bad=((cross(x)*original).sum(1)<=.05*area)|((cross(x)*reference).sum(1)<=0.)
        if not bad.any():
            return x
        ids=np.unique(t[bad])
        lower[ids]=upper[ids]
    return None

def validated_relief(reference, flat, skin, sheets, clean, local, spacing, measured, witnesses, tolerance):
    """Use a fractional restoration only when cloth order can also be recovered."""
    from gap_trial import preserve
    t = reference["triangles"]

    def feasible(vertices):
        check = {}
        preserve(dict(reference, position=vertices), flat, skin, sheets, check, register_result=False)
        return check["reason"] in ("clear", "repaired")

    if feasible(local):
        return local, "bounded native relief"
    # The fractional move protected skin but broke cloth contact. Retain the
    # whole measured stencil instead of fitting against the faulty guide.
    try:
        restored, _ = retain_source_contacts(flat, t, clean, spacing, witnesses, tolerance, fixed=measured)
    except ValueError:
        return None, None
    if (np.isfinite(restored).all() and np.array_equal(restored[measured], flat[measured])
            and not newly_collapsed_faces(clean, restored, t).any()
            and feasible(restored)):
        return restored, "native contact stencils"
    return None, None


def reconstruct_layers(reference, flat, analysis, field, output, settings=None, witness_data=None, *, source_contacts=False, panel=None):
    """Shared final constrained phase of actual-normal garment reconstruction."""
    from reconstruct_normal_map import error
    settings={} if settings is None else dict(settings)
    s=reference;t=s['triangles'];before=s['position'];count=len(before)
    if 'boundarySpacingVertex' in s:settings['spacing']=dict(vertices=s['boundarySpacingVertex'],weights=s['boundarySpacingWeight'],offset=s['boundarySpacingOffset'])
    skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    if not skin.any() or skin.all():
        return s,dict(status='No separate skin/clothing layers',constraints=0)
    authored=field.sample(np.repeat(s['sourceFace'],3),s['sourceBarycentric'].reshape(-1,3),False).reshape(-1,3,3)
    from garment_topology import physical_directions, physical_corner_normals
    direction, reverse = physical_directions(s, s['authoredCurveBaseline'], authored)
    fixed=np.zeros(count,bool);fixed[s['fixedNativeVertex']]=True
    if 'reconstructionHardVertices' in analysis:fixed[np.asarray(analysis['reconstructionHardVertices'],int)]=True
    from reference_surface import boundary_edges
    edges=np.asarray(boundary_edges(t),int)
    if len(edges):fixed[np.unique(edges[:,:2])]=True
    join_report={}
    if analysis.get('reconstructionControlPolicy'):
        if witness_data is None:witness_data=witnesses(flat,t,skin,settings.get('gap_limit',8.))
        if analysis.get('contactContours'):
            from garment_contact_contours import filter_witnesses
            witness_data,removed=filter_witnesses(witness_data,t,analysis['contactContours'])
            print('analyzed contact-contour comparisons excluded',removed,flush=True)
        if analysis['reconstructionControlPolicy'] in ('analysis-cloth-interiors-v2','analysis-surface-interiors-v3'):witness_data,join_report=scaffold_clearance(witness_data,s['authoredCurveBaseline'],t,settings.get('tolerance',1e-4))
        else:witness_data,join_report=fixed_join_clearance(witness_data,s['authoredCurveBaseline'],t,fixed,settings.get('tolerance',1e-4))
    cross=lambda p:np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    rim_controls=dict(releasedVertices=[],curves=[])
    if witness_data is not None and analysis.get('reconstructionControlPolicy')=='analysis-surface-interiors-v3':
        fixed,rim_controls=compatible_rim_controls(s,analysis,fixed,witness_data,settings.get('spacing'),settings.get('tolerance',1e-4))
    bounded_enabled=analysis.get('reconstructionControlPolicy')=='analysis-surface-interiors-v3' and 'reconstructionExplicitProtectedVertices' in analysis
    from reconstruction_shape_bounds import BoundedRepairStalled
    bounded_failure=None
    bounded_stall=None
    bounded_retried=False
    layer_times={}
    def bounded_repair(w,*,detect_stall=False):
        from reconstruction_shape_bounds import constrain as bounded_constrain
        measured=np.zeros(count,bool);measured[s['fixedNativeVertex']]=True;measured[np.asarray(analysis['reconstructionExplicitProtectedVertices'],int)]=True
        started=perf_counter()
        try:
            result,info=bounded_constrain(flat,t,before,skin,measured,w,spacing=settings.get('spacing'),smoothing_mm=settings.get('smoothing_mm',3.),cloth_fidelity=settings.get('cloth_fidelity',8.),tolerance=settings.get('tolerance',1e-4),detect_stall=detect_stall)
        finally:
            label='bounded_attempt' if detect_stall else 'full_budget_bounded_repair'
            layer_times[label]=perf_counter()-started
        info.update(measuredControlsRetained=True,generatedProfilesUsedAsFidelity=True)
        return result,info,measured
    scalar_failure=None;repair_vertices=np.array([],int);vector_failure=None
    started=perf_counter()
    try:
        new,w,report=constrain(flat,t,before,skin,fixed,direction,witness_data=witness_data,**settings)
        invalid=np.sum(cross(new)*cross(before),axis=1)<=0
        if invalid.any():scalar_failure=dict(reason='Normal-height correction folds faces',reversedTriangles=int(invalid.sum()),solve=report);repair_vertices=np.unique(t[invalid])
    except ValueError as problem:
        if witness_data is None:raise
        scalar_failure=dict(reason=str(problem));w=witness_data
        violated=w['sourceGapMm']-gaps(before,t,w)>settings.get('tolerance',1e-4)
        repair_vertices=np.unique(t[np.r_[w['skinFace'][violated],w['clothFace'][violated]]])
    finally:
        layer_times['normal_height_repair']=perf_counter()-started
    if scalar_failure is not None and bounded_enabled and source_contacts and panel is None:
        # A height guide that is already reversed relative to the native
        # garment can make native clearance and the guide's orientation
        # mutually inconsistent. Repair the reference before using its axes.
        invalid=(cross(flat)*cross(before)).sum(1)<=0.
        if invalid.any():
            measured=np.zeros(count,bool)
            measured[s['fixedNativeVertex']]=True
            measured[np.asarray(analysis.get('waistPins',[]),int)]=True
            spacing=settings.get('spacing')
            tol=settings.get('tolerance',1.e-4)
            started=perf_counter()
            try:
                clean,restored=retain_source_contacts(flat,t,before,spacing,None,tol)
                local=restore_fraction(flat,t,clean,w,spacing,measured,tol)
            except (ValueError,RuntimeError):
                local=None
            layer_times['native_relief']=perf_counter()-started
            if (local is not None and np.isfinite(local).all()
                    and not newly_collapsed_faces(before,local,t).any()
                    and np.array_equal(local[measured],flat[measured])
                    and np.max(w['sourceGapMm']-gaps(local,t,w),initial=0.)<=tol):
                started=perf_counter()
                chosen,method=validated_relief(s,flat,skin,np.asarray(analysis["sourceSheets"]),
                                               clean,local,spacing,measured,w,tol)
                layer_times["native_relief_contact_check"]=perf_counter()-started
                if chosen is not None:
                    before=clean
                    new=chosen
                    fixed=measured
                    report=dict(method=method,scalarAttempt=scalar_failure,
                                reversedGuideFaces=int(invalid.sum()),restoredVertices=restored)
                    scalar_failure=None
    if scalar_failure is not None:
        new=None
        if bounded_enabled and scalar_failure.get("reversedTriangles"):
            bounded_stall=dict(detector="vector first after scalar fold",iteration=0)
            print("Vector first",scalar_failure["reversedTriangles"],flush=True)
        elif bounded_enabled:
            # A feasible bounded 3D repair is preferable to spending the full
            # unrestricted tangent budget on an already failed height solve.
            try:
                new,report,fixed=bounded_repair(w,detect_stall=True);report['scalarAttempt']=scalar_failure
            except BoundedRepairStalled as problem:
                bounded_stall=problem.diagnostics
                print('Bounded source repair stalled',bounded_stall,flush=True)
            except ValueError as problem:bounded_failure=str(problem)
    if scalar_failure is not None and new is None:
        if settings.get('spacing') is not None:repair_vertices=np.union1d(repair_vertices,settings['spacing']['vertices'].ravel())
        from reconstruction_layer_vector import constrain as vector_constrain
        # Expand from detected failure faces, with no garment or anatomy mask.
        # Fixed controls are still eliminated from every displacement basis.
        for _ in range(3):repair_vertices=np.unique(t[np.isin(t,repair_vertices).any(1)])
        print('source layer vector repair',len(repair_vertices),'vertices',scalar_failure['reason'],flush=True)
        started=perf_counter()
        try:
            new,w,report=vector_constrain(flat,t,before,skin,fixed,w,directions=direction,repair_vertices=repair_vertices,**settings)
            report['scalarAttempt']=scalar_failure;report['vectorRepairVertices']=int(len(repair_vertices))
        except ValueError as problem:
            if analysis.get('reconstructionControlPolicy')!='analysis-surface-interiors-v3':raise
            vector_failure=str(problem);new=None;report=dict(scalarAttempt=scalar_failure,vectorFailure=vector_failure)
        finally:
            layer_times['vector_repair']=perf_counter()-started
    if bounded_enabled:
        from reconstruction_shape_bounds import unsupported_motion
        unsupported=unsupported_motion(s,flat,before,new) if new is not None else np.array([],int)
        invalid=new is not None and (np.sum(cross(new)*cross(before),axis=1)<=0).any()
        if bounded_stall is not None and new is not None:
            invalid=invalid or not np.isfinite(new).all() or newly_collapsed_faces(before,new,t).any()
        if new is None or len(unsupported) or invalid:
            previous=report
            if bounded_failure is None:
                try:
                    # After a scalar fold we went straight to vector repair.
                    # This is the first bounded solve, not a retry. Monitor it
                    # when the native contact fallback can preserve the joins.
                    monitor = bool(source_contacts and 'bounded_attempt' not in layer_times)
                    new,report,fixed=bounded_repair(w,detect_stall=monitor)
                except BoundedRepairStalled as problem:
                    if not source_contacts:
                        raise
                    bounded_stall=problem.diagnostics
                    bounded_failure=str(problem)
                except ValueError as problem:
                    if not source_contacts:
                        raise
                    bounded_failure=str(problem)
            if bounded_failure is not None:
                if not source_contacts:
                    raise ValueError('Source repair has no valid bounded solution: '+bounded_failure)
                fixed=np.zeros(count,bool)
                fixed[s['fixedNativeVertex']]=True
                fixed[np.asarray(analysis.get('waistPins',[]),int)]=True
                # A failed height guide must not supply flipped reference
                # faces to contact restoration. Keep a successful guide
                # untouched when its own layer solve already converged.
                if panel is None and np.any(np.einsum('ij,ij->i',cross(flat),cross(before)) <= 0):
                    before, _ = retain_source_contacts(flat,t,before,settings.get('spacing'),None,
                                                       settings.get('tolerance',1e-4))
                new, retained=retain_source_contacts(flat,t,before,settings.get('spacing'),w,
                                                     settings.get('tolerance',1e-4),panel,fixed)
                report=dict(method='native contact stencils',retainedVertices=retained)
                if not np.array_equal(new[fixed],flat[fixed]):
                    raise ValueError('Native contact reconstruction moved a source knot')
            bounded_retried=bounded_stall is not None and "full_budget_bounded_repair" in layer_times
            report.update(previousRepair=previous,unsupportedMotionVertices=unsupported.tolist())
    if bounded_failure is not None:report['boundedAttemptFailure']=bounded_failure
    if bounded_stall is not None:
        report['boundedStall']={**bounded_stall,'retriedWithFullBudget':bounded_retried}
    report['layerStageSeconds']=layer_times
    if new is None:raise ValueError(vector_failure)
    report['fixedJoinClearance']=join_report
    report['inferredRimCompatibility']=rim_controls
    move=np.linalg.norm(new-before,axis=1)
    collapsed=newly_collapsed_faces(before,new,t)
    report.update(minimumAreaMm2=float(areas(new[t]).min()),
                  newlyCollapsedFaces=np.flatnonzero(collapsed).tolist(),
                  inheritedTinyFaces=int((areas(before[t])<1e-9).sum()),
                  reversedAgainstCandidate=int((np.sum(cross(new)*cross(before),axis=1)<=0).sum()),
                  reversedAgainstFlat=int((np.sum(cross(new)*cross(flat),axis=1)<=0).sum()),
                  maximumMovementMm=float(move.max()),p95MovementMm=float(np.percentile(move,95)),
                  fixedMaximumMovementMm=float(move[fixed].max()) if fixed.any() else 0.,
                  derivedProfileMaximumMovementMm=float(move[np.asarray(analysis['reconstructionProtectedVertices'],int)].max()),
                  normalErrorBefore=error(before,t,s['normalMapTarget'],s['normalMapTargetValid']),
                  normalErrorAfter=error(new,t,s['normalMapTarget'],s['normalMapTargetValid']),
                  note='Analysis-classified hard controls and open joins remain exact. Released cloth-interior source samples remain free; derived non-hard profiles may yield to source layer clearance. Legacy analyses retain all original native pins. Finite witnesses do not certify global collision freedom.')
    for label,faces in [('skin',skin),('cloth',~skin)]:
        delta=move[np.unique(t[faces])]
        report[label+'MovementMm']=dict(maximum=float(delta.max()),p95=float(np.percentile(delta,95)))
    if len(w['sourceGapMm']):
        report.update(sourceClearanceBefore=dict(violationsOver01Mm=int(((w['sourceGapMm']-gaps(before,t,w))>.1).sum()),minimumGapMm=float(gaps(before,t,w).min())),
                      sourceClearanceAfter=dict(violationsOver01Mm=int(((w['sourceGapMm']-gaps(new,t,w))>.1).sum()),minimumGapMm=float(gaps(new,t,w).min())))
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'source-witnesses.npz',**w)
    np.savez_compressed(out/'coupling.npz',before=before,displacement=new-before,movementMm=move,fixedVertex=fixed,direction=direction,vectorRepairVertex=repair_vertices)
    (out/'layer-report.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['reversedAgainstCandidate'] or collapsed.any():
        raise ValueError('Layer reconstruction introduced invalid triangles')
    result=dict(s);result['position']=new;result['normal']=physical_corner_normals(new,t,reverse)
    derived=np.asarray(analysis['reconstructionProtectedVertices'],int)
    result['layerDerivedProfileVertex']=derived
    result['layerAdjustedProfileVertex']=derived[move[derived]>1e-6]
    result['fixedProfileVertex']=derived[fixed[derived]]
    result['fixedLayerVertex']=np.flatnonzero(fixed)
    result['method']=np.array('normal-map integration with source-layer constraints')
    return result,report
