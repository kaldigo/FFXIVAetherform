"""Minimal-displacement alignment of source-proven generated surface copies."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import factorized

def native_offsets(mesh,groups,rotations=None):
    t=mesh['triangles'];count=len(mesh['position'])
    corner=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourcePosition'][mesh['sourceFace']])
    raw=np.zeros((count,3));np.add.at(raw,t.ravel(),corner.reshape(-1,3));raw/=np.maximum(np.bincount(t.ravel(),minlength=count),1)[:,None]
    if 'nativeFlatPosition' in mesh:raw=mesh['nativeFlatPosition']
    offset=np.zeros_like(raw)
    for group in groups:
        value=raw[group]-raw[group[0]]
        offset[group]=value if rotations is None else value@rotations[group[0]].T
    return offset

def shared_basis(B,groups,frozen,position,offsets=None):
    from scipy.sparse import hstack
    if not groups:return B
    affected=np.concatenate(groups);rows=(affected[:,None]*3+np.arange(3)).ravel()
    remove=np.unique(B[rows].indices);keep=np.setdiff1d(np.arange(B.shape[1]),remove)
    rr=[];cc=[];vv=[];column=0
    for group in groups:
        if np.linalg.norm((position if offsets is None else position-offsets)[group]-(position if offsets is None else position-offsets)[group[0]],axis=1).max()>1e-7:raise ValueError('Physical copies separated before shared-motion solve')
        if frozen[group].any():continue
        block=None
        for vertex in group:
            candidate=B[3*vertex:3*vertex+3]
            if candidate.nnz:block=candidate;break
        if block is None:continue
        columns=np.unique(block.indices);u,s,_=np.linalg.svd(block[:,columns].toarray(),full_matrices=False)
        for vector in u[:,s>1e-10].T:
            for vertex in group:
                rr.extend((3*vertex+np.arange(3)).tolist());cc.extend([column]*3);vv.extend(vector.tolist())
            column+=1
    shared=coo_matrix((vv,(rr,cc)),shape=(B.shape[0],column)).tocsr()
    return hstack([B[:,keep],shared],format='csr')

def align(mesh,groups,locked=None,radius=18.,proposal_only=False,rotations=None):
    from supported_panel_guide import shell_operator
    from clean_reference import normals
    p=mesh['position'];t=mesh['triangles'];count=len(p)
    locked=np.zeros(count,bool) if locked is None else np.asarray(locked,bool)
    offset=native_offsets(mesh,groups,rotations);translated=p-offset
    parent=np.arange(count)
    for g in groups:
        pins=g[locked[g]]
        if len(pins)>1 and np.linalg.norm(translated[pins]-translated[pins[0]],axis=1).max()>1e-7:
            raise ValueError('Proven physical copies have conflicting protected positions')
        parent[g]=g[0]
    reps,index=np.unique(parent,return_inverse=True)
    P=coo_matrix((np.ones(count),(np.arange(count),index)),shape=(count,len(reps))).tocsr()
    K,mass=shell_operator(p,t);Q=diags(np.maximum(mass,1e-6))+radius**2*K
    H=(P.T@Q@P).tocsc();rhs=np.asarray(P.T@(Q@translated));x=translated[reps].copy()
    pinned=np.unique(index[locked]);free=np.setdiff1d(np.arange(len(reps)),pinned)
    for i in pinned:x[i]=translated[np.flatnonzero(locked&(index==i))[0]]
    if len(free):x[free]=factorized(H[free][:,free].tocsc())(rhs[free]-H[free][:,pinned]@x[pinned])
    q=np.asarray(P@x)+offset;before=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);after=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
    active=np.linalg.norm(before,axis=1)>1e-10;area=np.linalg.norm(after[active],axis=1)/np.linalg.norm(before[active],axis=1)
    opposed=active&(np.einsum('ij,ij->i',before,after)<=1e-6*np.einsum('ij,ij->i',before,before))
    movement=np.linalg.norm(q-p,axis=1);gap=max((np.linalg.norm((q-offset)[g]-(q-offset)[g[0]],axis=1).max() for g in groups),default=0.)
    audit=dict(groups=len(groups),vertices=sum(map(len,groups)),opposedFaces=int(opposed.sum()),minimumAreaRatio=float(area.min(initial=1)),maximumMovementMm=float(movement.max(initial=0)),p95MovementMm=float(np.percentile(movement,95)),protectedMaximumMovementMm=float(movement[locked].max(initial=0)),remainingCopyGapMm=float(gap))
    audit['adopted']=bool(not opposed.any() and area.min(initial=1)>=.1 and np.isfinite(q).all() and audit['protectedMaximumMovementMm']<1e-7)
    result=dict(mesh)
    if audit['adopted'] or proposal_only:
        result['position']=q;nn=normals(q,t);result['normal']=nn if mesh['normal'].ndim==2 else nn[t]
    return result,audit

def canonical_profile_locks(mesh,groups,canonical):
    locked=np.zeros(len(mesh['position']),bool);locked[np.asarray(mesh.get('fixedProfileVertex',[]),int)]=True
    primary=np.zeros(len(locked),bool);primary[np.unique(mesh['triangles'][canonical[mesh['sourceFace']]==mesh['sourceFace']])]=True
    translated=mesh['position']-native_offsets(mesh,groups)
    replaced=0
    for group in groups:
        pins=group[locked[group]]
        if len(pins)>1 and np.linalg.norm(translated[pins]-translated[pins[0]],axis=1).max()>1e-7:
            candidates=group[primary[group]]
            if len(candidates):locked[pins]=False;locked[candidates[0]]=True;replaced+=len(pins)-1
    return locked,replaced

def install(correspondence,output):
    import json
    from pathlib import Path
    import zone_refit,zone_layers,zone_stage_geometry
    from dense_physical_sheet_points import groups
    destination=Path(output);destination.mkdir(exist_ok=True)
    original_reconstruct=zone_refit.reconstruct;original_refit=zone_refit.refit;original_stage=zone_stage_geometry.prepare
    active_groups=[];active_offsets=None;events=[]
    def reconstruct(*args,**kwargs):
        mesh=original_reconstruct(*args,**kwargs);mesh=dict(mesh,nativeFlatPosition=np.load(args[1])['position']);canonical=np.load(correspondence)['canonicalNativeFace'];g=groups(mesh,canonical)
        if not g:return mesh
        locked,replaced=canonical_profile_locks(mesh,g,canonical);corrected,audit=align(mesh,g,locked)
        audit['contradictoryDuplicateFeatureLocksReplacedByCanonicalSample']=replaced
        (destination/'reconstruction.json').write_text(json.dumps(audit,indent=2))
        if not audit['adopted']:raise ValueError('Physical sheet reconstruction alignment is not orientation safe')
        corrected['fixedProfileVertex']=np.flatnonzero(locked)
        reconstruction=Path(args[5]);np.savez_compressed(reconstruction/'normal-map-reference.npz',**corrected)
        return corrected
    def prepare(mesh,candidate,binding,zones,graph,solved,*args,**kwargs):
        nonlocal active_offsets
        q,reference,shell,orientation=original_stage(mesh,candidate,binding,zones,graph,solved,*args,**kwargs)
        if not active_groups:return q,reference,shell,orientation
        exact=binding['uvBackedVertex'].copy()
        skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
        exact[np.unique(mesh['triangles'][skin])]=True
        corrected,audit=align(dict(mesh,position=q),active_groups,exact,proposal_only=True,rotations=binding['bodyRotation'])
        audit['rawProjectionOrientationSafe']=audit['adopted']
        q=corrected['position']
        from zone_final_acceptance import source_orientation
        check=source_orientation(mesh,q,binding,zones,graph,solved['assemblyFrame'],solved['zones'])
        if check['opposedFaces'] or check['collapsedFaces']:
            from shared_surface_orientation import build
            engine=Path(zone_refit.__file__).resolve().parents[2]
            repair=build(engine)
            from zone_final_acceptance import carrier_reference_field
            _,current_reference=source_orientation(mesh,q,binding,zones,graph,solved['assemblyFrame'],solved['zones'],return_reference=True)
            field=carrier_reference_field(mesh,zones,graph,current_reference,solved['zones'])
            q,orientation_repair=repair(mesh['position'],mesh['triangles'],q,field,exact,active_groups)
            audit['sharedOrientationRepair']=orientation_repair
            check=source_orientation(mesh,q,binding,zones,graph,solved['assemblyFrame'],solved['zones'])
            if check['opposedFaces'] or check['collapsedFaces']:
                from zone_stage_geometry import StageGeometryError
                raise StageGeometryError('Shared physical orientation repair did not resolve transported source orientation',audit=check)
        active_offsets=np.zeros_like(q)
        for group in active_groups:active_offsets[group]=q[group]-q[group[0]]
        audit['adopted']=True
        events.append(audit);(destination/'fit-stage-alignments.json').write_text(json.dumps(events,indent=2))
        return q,reference,shell,orientation
    def refit(prepared,*args,**kwargs):
        nonlocal active_groups,active_offsets
        mesh=dict(np.load(Path(prepared)/'source.npz'));canonical=np.load(correspondence)['canonicalNativeFace'];active_groups=groups(mesh,canonical);active_offsets=native_offsets(mesh,active_groups)
        return original_refit(prepared,*args,**kwargs)
    from shared_basis_fast import shared_basis as fast_basis
    zone_layers.native_alias_basis=lambda B,frozen,q:fast_basis(B,active_groups,frozen,q,active_offsets)
    zone_stage_geometry.prepare=prepare;zone_refit.reconstruct=reconstruct;zone_refit.refit=refit

if __name__=='__main__':
    import os,sys,json,time
    from pathlib import Path
    W=Path(__file__).resolve().parent;engine=W.parents[1]/'.work/aetherloom-design-refit-cases/shared/engine-r55'
    sys.path[:0]=[str(W),str(engine/'runtime/refit'),str(engine/'tools/zone-analysis')]
    from dense_physical_sheet_points import groups
    case=Path(sys.argv[1]);mesh=dict(np.load(case/'output/geometry/source.npz'));canonical=np.load(case/'physical-sheet-analysis/correspondence.npz')['canonicalNativeFace'];g=groups(mesh,canonical)
    locked=np.zeros(len(mesh['position']),bool);locked[np.asarray(mesh.get('fixedProfileVertex',[]),int)]=True
    # Diagnostic: hold the canonical feature sample, rather than two different
    # reconstructed positions for one proven native physical point.
    primary=np.zeros(len(locked),bool)
    primary[np.unique(mesh['triangles'][canonical[mesh['sourceFace']]==mesh['sourceFace']])]=True
    duplicate_locks=0
    for group in g:
        pins=group[locked[group]]
        if len(pins)>1 and np.linalg.norm(mesh['position'][pins]-mesh['position'][pins[0]],axis=1).max()>1e-7:
            candidates=group[primary[group]]
            if not len(candidates):continue
            locked[pins]=False;locked[candidates[0]]=True;duplicate_locks+=len(pins)-1
    start=time.perf_counter();corrected,audit=align(mesh,g,locked);audit['seconds']=time.perf_counter()-start
    audit['contradictoryDuplicateFeatureLocksReplacedByCanonicalSample']=duplicate_locks
    dest=case/'dense-physical-sheet-proof';dest.mkdir(exist_ok=False)
    (dest/'audit.json').write_text(json.dumps(audit,indent=2))
    if audit['adopted']:np.savez_compressed(dest/'source.npz',**corrected)
    print(json.dumps(audit),flush=True)
