"""Outfit analysis produces explicit feature data consumed by shared solvers."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from garment_topology import weld_garment,native_vertex_ids
from garment_free_rims import detect_free_rims


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def incidence(triangles):
    result={}
    for face,tri in enumerate(triangles):
        for a,b in [(0,1),(1,2),(2,0)]:result.setdefault(tuple(sorted(map(int,tri[[a,b]]))),[]).append(face)
    return result


def chains(edges):
    """Split branches into open chains, then enumerate the remaining cycles."""
    adj={};remaining=set(tuple(sorted(map(int,e))) for e in edges);result=[]
    for a,b in remaining:adj.setdefault(a,[]).append(b);adj.setdefault(b,[]).append(a)
    def walk(start,following):
        nodes=[start];previous=start;current=following
        remaining.remove(tuple(sorted((start,following))))
        while True:
            if current==start:return nodes,True
            nodes.append(current)
            if len(adj[current])!=2:return nodes,False
            choices=[x for x in sorted(adj[current]) if tuple(sorted((current,x))) in remaining]
            if not choices:return nodes,False
            following=choices[0];remaining.remove(tuple(sorted((current,following))));previous,current=current,following
    for start in sorted(adj):
        if len(adj[start])==2:continue
        for neighbour in sorted(adj[start]):
            if tuple(sorted((start,neighbour))) in remaining:result.append(walk(start,neighbour))
    while remaining:
        a,b=min(remaining);result.append(walk(a,b))
    return result


def material_roles(source,materials=None,overrides=None):
    """Shader metadata supplies skin roles; unknown materials stay unknown."""
    materials=[] if materials is None else materials;overrides={} if overrides is None else overrides
    ids=np.unique(source['sourceMaterial']);roles={};warnings=[]
    for mid in ids:
        key=str(int(mid));shader=materials[int(mid)]['material']['ShaderPackage']['Name'] if int(mid)<len(materials) else ''
        role=overrides.get(key,'skin' if shader=='skin.shpk' else 'cloth' if shader in ('character.shpk','characterlegacy.shpk','characterstockings.shpk') else 'unknown')
        if role not in ('skin','cloth','rigid','unknown'):raise ValueError('Unsupported material role: '+role)
        roles[key]=dict(role=role,shader=shader)
        if role=='unknown':warnings.append('Material '+key+' has unknown semantics; no skin-specific smoothing applied')
    return roles,warnings


def analyze(source,refined,materials=None,role_overrides=None,profile_radius_mm=None,sharp_angle_degrees=40.,extra_protected_vertices=(),native_attachment_vertices=(),native_rigid_faces=()):
    """No anatomical coordinates, expected loop counts or outfit group names."""
    from array_archive import cache_arrays
    source,refined=cache_arrays(source),cache_arrays(refined)
    v,t=weld_garment(source);p=refined['position'];rt=refined['triangles'];parent=refined['sourceFace'];bc=refined['sourceBarycentric']
    roles,warnings=material_roles(source,materials,role_overrides);mid=source['sourceMaterial'];native_skin=np.array([roles[str(int(x))]['role']=='skin' for x in mid])
    native_rigid=np.array([roles[str(int(x))]['role']=='rigid' for x in mid]);native_rigid[np.asarray(native_rigid_faces,int)]=True;native_rigid&=~native_skin
    inc=incidence(t);groups={};profile_edges=set();reconstruction_edges=set();skin_edges=[];skin_seeds=set();sharp=[]
    tri=v[t];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]
    for edge,hits in inc.items():
        mids=sorted(set(map(int,mid[hits])));kind=None
        if len(hits)==1:kind='open_boundary'
        elif len(hits)>2:kind='nonmanifold';warnings.append('Nonmanifold native edge '+str(edge))
        elif len(mids)>1:kind='material_boundary'
        elif len(hits)==2 and native_rigid[hits[0]]!=native_rigid[hits[1]]:kind='construction_boundary'
        elif np.degrees(np.arccos(np.clip(n[hits[0]]@n[hits[1]],-1,1)))>sharp_angle_degrees:
            sharp.append(edge)
            # Cloth folds still need the authored normal relief. A geometric
            # crease alone is not evidence that every subdivided point is a
            # hard positional control. Skin compression/rigid edges are.
            authored=[source['sourceNormal'][f,[int(np.flatnonzero(t[f]==vertex)[0]) for vertex in edge]] for f in hits]
            normal_break=np.min(np.sum(authored[0]*authored[1],axis=1))<np.cos(np.radians(sharp_angle_degrees))
            if native_rigid[hits].any() or (native_skin[hits].any() and normal_break):
                profile_edges.add(edge);reconstruction_edges.add(edge)
        if kind:
            groups.setdefault((kind,tuple(mids)),[]).append(edge);profile_edges.add(edge);reconstruction_edges.add(edge)
        if native_skin[hits].any():
            skin_edges.append(edge)
            if kind in ('material_boundary','open_boundary'):skin_seeds.update(edge)
    # Protect authored skin profiles near contact rims by surface distance,
    # independently of the garment's orientation or world-space location.
    radius=0.
    if skin_edges and skin_seeds:
        se=np.array(skin_edges);length=np.linalg.norm(v[se[:,0]]-v[se[:,1]],axis=1)
        radius=float(profile_radius_mm if profile_radius_mm is not None else 3*np.median(length))
        graph=coo_matrix((np.r_[length,length],(np.r_[se[:,0],se[:,1]],np.r_[se[:,1],se[:,0]])),shape=(len(v),len(v))).tocsr()
        distance=dijkstra(graph,directed=False,indices=np.array(sorted(skin_seeds)),min_only=True,limit=radius)
        for edge in skin_edges:
            if np.max(distance[list(edge)])<=radius:profile_edges.add(edge)
    # Native skin/cloth sampling points are not fastenings. Source normals
    # constrain their curvature; only seams, attachments and authored sharp
    # profiles are exact. A coarse faceted skin edge or a contact-neighborhood
    # radius must not freeze a smooth skin interior to its low-poly samples.
    uv_seams=[]
    if 'sourceUv' in source:
        for edge,hits in inc.items():
            if len(hits)!=2:continue
            values=[source['sourceUv'][f,[int(np.flatnonzero(t[f]==vertex)[0]) for vertex in edge]] for f in hits]
            if not np.allclose(values[0],values[1],atol=1e-7,rtol=0):uv_seams.append(edge)
    hard_edges={e for edges in groups.values() for e in edges}
    blocked=set(map(int,native_attachment_vertices))
    for edge in reconstruction_edges:blocked.update(edge)
    for face,tri_ids in enumerate(t):
        if roles[str(int(mid[face]))]['role'] not in ('cloth','skin') or native_rigid[face]:blocked.update(map(int,tri_ids))
    if blocked and (min(blocked)<0 or max(blocked)>=len(v)):raise ValueError('Native attachment vertex outside source topology')
    # Explicit fastening addresses apply to their coincident sheet aliases too.
    if len(native_attachment_vertices):
        from scipy.spatial import cKDTree
        for hits in cKDTree(v).query_ball_point(v[list(native_attachment_vertices)],1e-6):blocked.update(hits)
    native_ids=native_vertex_ids(t,refined,len(v))
    if np.max(np.linalg.norm(p[native_ids]-v,axis=1))>1e-3:raise ValueError('Refined control surface must contain native vertices; analyze before reconstruction')
    explicit_protected=set(map(int,extra_protected_vertices))
    fixed=set(map(int,native_ids[sorted(blocked)]));fixed.update(explicit_protected);hard_fixed=set(fixed);edge_lift={e:set() for edges in groups.values() for e in edges}
    # Native barycentric lineage lifts features to arbitrary refinement density.
    for face in range(len(rt)):
        for corner in range(3):
            for zero in np.flatnonzero(abs(bc[face,corner])<1e-12):
                edge=tuple(sorted(map(int,t[parent[face],[(zero+1)%3,(zero+2)%3]])))
                vertex=int(rt[face,corner])
                if edge in reconstruction_edges:fixed.add(vertex)
                if edge in hard_edges:hard_fixed.add(vertex)
                if edge in edge_lift:edge_lift[edge].add(vertex)
    curves=[];feature_vertices=set();boundary_edges=[]
    for (kind,mids),native_edges in sorted(groups.items()):
        refined_edges=[]
        for edge in native_edges:
            ids=np.array(sorted(edge_lift[edge]),int)
            if len(ids)<2:continue
            vector=v[edge[1]]-v[edge[0]];order=np.argsort((p[ids]-v[edge[0]])@vector);ids=ids[order]
            refined_edges.extend(zip(ids[:-1],ids[1:]));feature_vertices.update(map(int,ids))
        if kind=='material_boundary':boundary_edges.extend(refined_edges)
        for ids,closed in chains(refined_edges):
            curves.append(dict(id='feature-'+str(len(curves)),kind=kind,materials=list(mids),roles=[roles[str(x)]['role'] for x in mids],closed=closed,vertices=ids,shapeConstraint=kind in ('material_boundary','open_boundary','construction_boundary')))
    free_rims,rim_report=detect_free_rims(v,t,mid,roles,inc,chains,sharp_angle_degrees,native_attachment_vertices)
    released=np.setdiff1d(native_ids,np.array(sorted(fixed),int))
    released_skin=np.intersect1d(released,native_ids[np.unique(t[native_skin])])
    released_cloth=np.intersect1d(released,native_ids[np.unique(t[[roles[str(int(x))]['role']=='cloth' for x in mid]])])
    result=dict(schema=2,reconstructionControlPolicy='analysis-surface-interiors-v3',reconstructionExplicitProtectedVertices=sorted(explicit_protected),reconstructionReleasedNativeVertices=released.tolist(),reconstructionFixedNativeVertices=sorted(set(map(int,native_ids))&fixed),reconstructionHardVertices=sorted(hard_fixed),uvSeamNativeEdges=[list(e) for e in uv_seams],reconstructionBoundaryCurves=free_rims,freeRimAnalysis=rim_report,units='mm',materialRoles=roles,profileRadiusMm=radius,sharpAngleDegrees=sharp_angle_degrees,sharpNativeEdges=[list(e) for e in sharp],curves=curves,warnings=warnings,
                nativeVertices=native_ids.tolist(),rigidNativeFaces=np.flatnonzero(native_rigid).tolist(),reconstructionProtectedVertices=sorted(fixed),featureVertices=sorted(feature_vertices),
                skinFace=np.flatnonzero(native_skin[parent]).tolist(),materialBoundaryEdges=[list(map(int,e)) for e in boundary_edges],
                summary=dict(nativeVertices=len(native_ids),releasedSkinInteriorVertices=len(released_skin),releasedClothInteriorVertices=len(released_cloth),protectedProfileVertices=len(fixed),featureCurves=len(curves),sharpNativeEdges=len(sharp)))
    from garment_contact_contours import detect
    result['contactContours']=detect(source,refined,result)
    return result


def save_analysis(path,analysis,source_path,control_path):
    analysis['inputHashes']={str(source_path):digest(source_path),str(control_path):digest(control_path)}
    Path(path).write_text(json.dumps(analysis,indent=2)+'\n')
