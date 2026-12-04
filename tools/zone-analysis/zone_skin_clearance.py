"""Local coupled clearance, preserving skin/UV anchors and soft support estimates."""
import numpy as np
from mesh_crossings import crossing_pairs
from zone_adaptive_contacts import contact_rows,source_contact_rows
from zone_layers import enforce_layers,layer_rows,build_layer_context,validate_layer_context
from scipy.sparse import vstack
from zone_native_shells import counterpart_contact
from zone_contact_geometry import proper_mask
from mesh_crossings_cache import CrossingCache

def skin_pairs(q,t,skin,cache=None):
    cloth=np.flatnonzero(~skin);body=np.flatnonzero(skin)
    if not len(cloth) or not len(body):return np.empty((0,2),int)
    pair=(crossing_pairs if cache is None else cache.query)(q[t[cloth]],q[t[body]])
    pair=np.c_[cloth[pair[:,0]],body[pair[:,1]]]
    return pair[~np.any(t[pair[:,0],:,None]==t[pair[:,1],None,:],axis=(1,2))]

def repair(p,t,q,initial,binding,report,graph,native,cloth,shell_pairs,include_existing_clothing=False,assembly_frame=None,native_shells=None,rigid_shells=True,source_native_positions=None,source_reference_normals=None,context=None,contact_strategy='source-finite'):
    skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    if context is None:context=build_layer_context(p,t,graph['faceZone'],report,skin,native=native)
    else:validate_layer_context(context,p,t,graph['faceZone'],report,skin,8.)
    if 'contactNativeFaces' not in context:context['contactNativeFaces']=native.copy()
    elif not np.array_equal(context['contactNativeFaces'],native):raise ValueError('Contact cache belongs to different native face lineage')
    if 'sourceSkinContactKeys' not in context:
        source=skin_pairs(p,t,skin);context['sourceSkinContactKeys']={tuple(map(int,row)) for row in native[source]}
    inherited=context['sourceSkinContactKeys'];skin_cache=context.setdefault('skinCrossingCache',CrossingCache())
    def novel(v):
        pairs=skin_pairs(v,t,skin,skin_cache)
        pairs=np.array([pair for pair in pairs if tuple(map(int,native[pair])) not in inherited],int).reshape(-1,2)
        return pairs[proper_mask(v,t,pairs,source=p)]
    original=novel(q);original_skin_keys={tuple(map(int,v)) for v in native[original]};result=q.copy();history=[];seen=set();ordering={};movable=np.empty(0,int)
    if not len(original) and not include_existing_clothing:
        return result,dict(initialNovelSkinClothPairs=0,remainingNovelSkinClothPairs=0,introducedClothingPairs=0,passes=[],maximumMovementMm=0.,movedVertices=0,skinMovementMm=0.,rootMovementMm=0.,uvMovementMm=0.,supportPolicy='No new skin contact; existing geometry retained')
    cf=np.flatnonzero(~skin)
    pair_cache=context.setdefault('clothCrossingCache',CrossingCache())
    cloth_cache={}
    def cloth_pairs(v):
        if cloth_cache.get('position') is not v:
            query=crossing_pairs if v is p else pair_cache.query
            cloth_cache.update(position=v,pairs=cf[query(v[t[cf]],v[t[cf]],self_faces=t[cf])])
        return cloth_cache['pairs']
    cloth_baseline=set() if include_existing_clothing else {tuple(sorted(map(int,row))) for row in native[cloth_pairs(q)]}
    if 'sourceClothingContactKeys' not in context:context['sourceClothingContactKeys']={tuple(sorted(map(int,row))) for row in native[cloth_pairs(p)]}
    cloth_source=context['sourceClothingContactKeys']
    cloth_baseline|=cloth_source
    root_arrays=[v for v in graph['roots'].values() if len(v)];roots=np.unique(np.concatenate(root_arrays)) if root_arrays else np.empty(0,int)
    shell_zones=set()
    if include_existing_clothing and len(shell_pairs):
        first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3))
        shell_zones={tuple(sorted(map(int,graph['faceZone'][first[pair]]))) for pair in shell_pairs}
    source_n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);source_n/=np.maximum(np.linalg.norm(source_n,axis=1)[:,None],1e-20)
    def shell_contact(pair):
        if counterpart_contact(native_shells,int(native[pair[0]]),int(native[pair[1]])):return True
        if tuple(sorted(map(int,graph['faceZone'][pair]))) not in shell_zones or float(source_n[pair[0]]@source_n[pair[1]])>=-.98:return False
        return source_native_positions is None or bool(np.linalg.norm(source_native_positions[native[pair[0]],:,None]-source_native_positions[native[pair[1]],None,:],axis=2).min()<.01)
    if include_existing_clothing and cloth is not None:
        keep=np.array([not shell_contact(pair) for pair in np.c_[cloth['childFace'],cloth['hostFace']]],bool)
        cloth={k:v[keep] for k,v in cloth.items()}
    def all_novel_cloth(v):
        return np.array([pair for pair in cloth_pairs(v) if native[pair[0]]!=native[pair[1]] and tuple(sorted(map(int,native[pair]))) not in cloth_baseline],int).reshape(-1,2)
    def introduced_cloth(v):
        pairs=np.array([pair for pair in all_novel_cloth(v) if not shell_contact(pair)],int).reshape(-1,2)
        return pairs[proper_mask(v,t,pairs,source=p)]
    initial_pairs=introduced_cloth(q);initial_cloth=int(len(initial_pairs));initial_keys={tuple(sorted(map(int,row))) for row in native[initial_pairs]}
    for iteration in range(48):
        pairs=np.r_[novel(result),introduced_cloth(result)]
        # A layer can finish completely behind a nearby finite surface without
        # crossing its edges. Include genuine source-order deficits, rather
        # than relying on triangle intersections to discover every repair.
        finite=layer_rows(p,t,result,graph['faceZone'],report,skin,cloth=cloth,finite_hosts=True,context=context) if include_existing_clothing else None
        bad=np.flatnonzero(finite[1]-finite[0]@result.ravel()>1e-3) if finite is not None else np.empty(0,int)
        if not len(pairs) and not len(bad):break
        fresh=np.array([pair for pair in pairs if tuple(pair) not in seen],int).reshape(-1,2);seen.update(map(tuple,fresh))
        # Rebuild finite witnesses in their current host frames. Keep resolved
        # contacts active while they still overlap the host, so a later repair
        # cannot reopen them. Obsolete infinite planes never accumulate.
        active_contacts=np.asarray(sorted(seen),int).reshape(-1,2)
        exact=binding['uvBackedVertex'].copy();exact[np.unique(t[skin])]=True
        if not len(active_contacts):separation=None
        elif contact_strategy=='source-finite':separation=source_contact_rows(p,result,t,active_contacts,skin,cache=context.setdefault('sourceContactRowsCache',{}))
        elif contact_strategy=='adaptive-support':separation=contact_rows(p,result,t,active_contacts,skin,exact,ordering=ordering,cache=context.setdefault('adaptiveContactRowsCache',{}))
        else:raise ValueError('Unknown contact discretization')
        audit=dict(finiteContactPairs=len(active_contacts),finiteContactRows=0 if separation is None else len(separation[1]))
        if separation is None and not len(bad):history.append(dict(pairs=len(pairs),**audit));break
        patch=np.unique(t[pairs])
        if len(bad):patch=np.union1d(patch,finite[0][bad].indices//3)
        for _ in range(2):patch=np.unique(t[np.isin(t,patch).any(1)])
        if len(shell_pairs):patch=np.union1d(patch,shell_pairs[np.isin(shell_pairs,patch).any(1)].ravel())
        movable=np.union1d(movable,patch);frozen=np.ones(len(p),bool);frozen[movable]=False
        frozen[np.unique(t[skin])]=True;frozen[binding['uvBackedVertex']]=True
        before=result.copy()
        result,solve=enforce_layers(p,t,result,initial,binding['bodyRotation'],binding['uvBackedVertex'],report,graph,cloth=cloth,shell_pairs=shell_pairs,separation=separation,repair_vertices=movable,clearance_controls=frozen,soft_controls=roots,coupled_shells=include_existing_clothing and rigid_shells,finite_hosts=include_existing_clothing,source_reference_normals=source_reference_normals,context=context)
        history.append(dict(pairs=len(pairs),finiteOrderDeficits=len(bad),**audit,solve=solve))
        if not len(fresh) and float(np.linalg.norm(result-before,axis=1).max(initial=0))<1e-8:break
    final=novel(result);movement=np.linalg.norm(result-q,axis=1);all_pairs=all_novel_cloth(result);independent=introduced_cloth(result);remaining=len(independent);final_keys={tuple(sorted(map(int,row))) for row in native[independent]}
    new_skin_keys={tuple(map(int,v)) for v in native[final]}-original_skin_keys
    return result,dict(initialNovelSkinClothPairs=len(original),remainingNovelSkinClothPairs=len(final),introducedSkinNativeRegions=[list(v) for v in sorted(new_skin_keys)],initialClothingPairs=initial_cloth,remainingClothingPairs=remaining,remainingPairedShellContacts=sum(shell_contact(pair) for pair in all_pairs),remainingBoundaryOnlyContacts=int(len(all_pairs)-remaining-sum(shell_contact(pair) for pair in all_pairs)),introducedIndependentNativeRegions=[list(v) for v in sorted(final_keys-initial_keys)],pairedShellContactsExcludedFromIndependentSeparation=bool(include_existing_clothing),introducedClothingPairs=remaining,passes=history,maximumMovementMm=float(movement.max(initial=0)),movedVertices=int((movement>1e-6).sum()),skinMovementMm=float(movement[np.unique(t[skin])].max(initial=0)),rootMovementMm=float(movement[roots].max(initial=0)),uvMovementMm=float(movement[binding['uvBackedVertex']].max(initial=0)),supportPolicy='Estimated roots have additional local movement stiffness; shared skin and trusted UV attachments remain exact')
