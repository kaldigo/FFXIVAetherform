"""One saved surface correspondence for skin geometry, motion and rendering."""
import json
from pathlib import Path
import numpy as np
from reference_surface import patches,evaluate
from clean_reference import normals
from garment_geometry import operator,body_rotations,project_rotation
from mesh_corner_groups import corner_groups


def policy(mesh):
    registry=json.loads(Path(__file__).with_name('skin-offset-policy.json').read_text())
    key=str(np.asarray(mesh.get('sourceModelHash','')).item())
    row=registry['sources'].get(key,dict(mode=registry['default']))
    if row['mode'] not in ('off','broad','full'):raise ValueError('Unknown skin shaping policy')
    return row


def reconcile(vertex,face,bary,atlas,source_controls,target_controls,source_position=None,physical_face=None,physical_bary=None,conflicting_vertices=()):
    """Physical aliases share an AF edge; their render charts stay distinct."""
    bt=atlas['bodyTriangles'];mapped=atlas['mappedPosition']
    source=evaluate(source_controls,face,bary);target=evaluate(target_controls,face,bary);records=[]
    conflicting_vertices=set(conflicting_vertices)
    for v,hits in corner_groups(vertex):
        spread=max(np.linalg.norm(source[hits]-source[hits[0]],axis=1).max(),np.linalg.norm(target[hits]-target[hits[0]],axis=1).max())
        if spread<=1e-3:continue
        common=sorted(set.intersection(*(set(map(int,bt[f])) for f in face[hits])))
        if len(common) not in (1,2):
            # Some native seam charts disagree in the source body as well as
            # the target. They cannot both be trusted physical attachments.
            # Keep their already-saved render addresses, and use the existing
            # geometric address only where the binder proved that conflict.
            # A distant projection or a valid UV attachment is never replaced.
            source_spread=np.linalg.norm(source[hits]-source[hits[0]],axis=1).max()
            if source_position is not None and abs(source_position[v,0])>1e-3 and v in conflicting_vertices and source_spread>1e-3 and physical_face is not None and physical_bary is not None:
                f=physical_face[v];bc=physical_bary[v]
                point=evaluate(source_controls,np.asarray([f]),bc[None])[0]
                distance=float(np.linalg.norm(point-source_position[v]))
                if distance<=2.*spread:
                    face[hits]=f;bary[hits]=bc
                    source[hits]=point;target[hits]=evaluate(target_controls,np.asarray([f]),bc[None])[0]
                    records.append(dict(vertex=int(v),spreadBeforeMm=float(spread),physicalSourceDistanceMm=distance,method='source-proven conflicting charts; existing physical address',textureCornersRetained=True))
                    continue
            # A native centre seam can address both flanks of an AF cleft.
            # Texture aliases are valid, but a single physical vertex must
            # stay on the actual mapped body's centre line.
            mirrored=np.linalg.norm(target[hits,None]*[-1,1,1]-target[hits][None],axis=2).min(1).max()<.1
            if source_position is None or abs(source_position[v,0])>1e-3 or not mirrored:
                raise ValueError('Mapped skin aliases have no common body edge: '+str(v))
            centre_vertex=(abs(mapped[:,0])<1e-3)&(abs(atlas['targetPosition'][:,0])<1e-3)
            edges=np.sort(bt[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
            edges=np.unique(edges[centre_vertex[edges].all(1)],axis=0)
            if not len(edges):raise ValueError('Body map has no physical centre seam')
            point=source[hits].mean(0);a=mapped[edges[:,0]];edge=mapped[edges[:,1]]-a
            u=np.clip(np.einsum('ni,ni->n',point-a,edge)/np.maximum((edge*edge).sum(1),1e-20),0,1)
            distances=np.linalg.norm(a+u[:,None]*edge-point,axis=1);k=distances.argmin()
            if distances[k]>max(2.*spread,1e-3):raise ValueError('Physical centre seam is remote from UV aliases')
            common=edges[k].tolist();w=np.array([1-u[k],u[k]])
            physical_face=np.flatnonzero(np.isin(bt,common).sum(1)==2)[0]
            face[hits]=physical_face
            for h in hits:
                bary[h]=0
                for j,weight in zip(common,w):bary[h,np.flatnonzero(bt[physical_face]==j)[0]]=weight
            source[hits]=evaluate(source_controls,face[hits],bary[hits]);target[hits]=evaluate(target_controls,face[hits],bary[hits])
            records.append(dict(vertex=int(v),spreadBeforeMm=float(spread),method='source-proven bilateral centre seam'))
            continue
        if len(common)==1:w=np.ones(1)
        else:
            a,b=mapped[common];edge=b-a;u=np.clip((source[hits].mean(0)-a)@edge/max(float(edge@edge),1e-20),0,1);w=np.array([1-u,u])
        for h in hits:
            bary[h]=0
            for j,weight in zip(common,w):bary[h,np.flatnonzero(bt[face[h]]==j)[0]]=weight
        source[hits]=evaluate(source_controls,face[hits],bary[hits]);target[hits]=evaluate(target_controls,face[hits],bary[hits])
        records.append(dict(vertex=int(v),spreadBeforeMm=float(spread)))
    return source,target,records


def geometry_addresses(vertex,render_face,render_bary,atlas,source_controls,target_controls,binding,source_position,trusted=None):
    """Physical correspondence owns geometry; chart selection owns rendering."""
    face=binding['bodyFace'][vertex].copy();bary=binding['bodyBary'][vertex].copy();records=[]
    # Where no source UV supplies a physical pin, use the completed map's
    # interpolated correspondence. A nearest-surface seed is not equivalent:
    # it can move an estimated corner across its trusted neighbours. Texture
    # chart selection still cannot overrule a registered or canonical pin.
    if trusted is not None:
        estimated=np.zeros(len(vertex),bool)
        canonical=binding.get('canonicalBodyCutVertex',np.zeros(len(source_position),bool))
        for v,hits in corner_groups(vertex):
            if trusted[hits].any() or canonical[v]:continue
            common=set.intersection(*(set(map(int,atlas['bodyTriangles'][f])) for f in render_face[hits]))
            if len(common) in (1,2):estimated[hits]=True;continue
            source=evaluate(source_controls,render_face[hits],render_bary[hits])
            target=evaluate(target_controls,render_face[hits],render_bary[hits])
            spread=max(np.linalg.norm(source-source[0],axis=1).max(),np.linalg.norm(target-target[0],axis=1).max())
            if spread<=1e-3:estimated[hits]=True
            else:records.append(dict(vertex=int(v),method='Registered physical estimate retained; render charts have no common physical edge',spreadBeforeMm=float(spread)))
        if estimated.any():
            f=render_face[estimated].copy();bc=render_bary[estimated].copy()
            _,_,updates=reconcile(vertex[estimated],f,bc,atlas,source_controls,target_controls,source_position)
            face[estimated]=f;bary[estimated]=bc;records.extend(updates)
    # Retain the source-proven bilateral centre correction. An ordinary chart
    # boundary (including top/legs) cannot replace a registered physical pin.
    centre=abs(source_position[vertex,0])<1e-3
    for v,hits in corner_groups(vertex,centre):
        points=evaluate(target_controls,render_face[hits],render_bary[hits])
        if not (points[:,0].min()<-1e-3 and points[:,0].max()>1e-3):continue
        mirrored=np.linalg.norm(points[:,None]*[-1,1,1]-points[None],axis=2).min(1).max()<.1
        if not mirrored:continue
        f=render_face[hits].copy();bc=render_bary[hits].copy()
        _,_,updates=reconcile(vertex[hits],f,bc,atlas,source_controls,target_controls,source_position)
        face[hits]=f;bary[hits]=bc;records.extend(updates)
    return face,bary,records


def apply(mesh,analysis,atlas,binding,report):
    from zone_binding import lookup
    sf=np.asarray(analysis['skinFace'],int);t=mesh['triangles'];vertices=t[sf].ravel();bt=atlas['bodyTriangles']
    row=policy(mesh);report['skinOffsetPolicy']=row['mode']
    if not len(vertices):return binding,report
    original_initial=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],binding['offsetSourcePosition']-binding['sourceAnchor'])
    query=binding['uv'][sf].reshape(-1,2)
    face,bary,ambiguous=lookup(atlas['targetUv'],query,atlas['mappedPosition'][bt])
    if ambiguous:raise ValueError('Completed skin map has overlapping physical targets')
    if (face<0).any():raise ValueError('AF render address missing from completed skin map')
    # Physical aliases may need a common movement address even when their
    # valid texture corners belong to opposite sides of a render seam.
    chart_uv=query.copy();chart_face=face.copy();chart_bary=bary.copy()
    # An estimated texture corner cannot overrule a trusted source-UV address
    # at the same physical vertex. Keep genuine mapped seam charts separate.
    trusted=binding.get('sourceUvBackedCorner',np.zeros(t.shape,bool))[sf].ravel()
    source_points=np.einsum('ni,nij->nj',bary,atlas['mappedPosition'][bt[face]])
    repaired=0
    groups=list(corner_groups(vertices))
    for v,hits in groups:
        known=hits[trusted[hits]];estimated=hits[~trusted[hits]]
        if not len(known):continue
        if not len(estimated):continue
        k=known[0]
        bad=estimated[np.linalg.norm(source_points[estimated]-source_points[k],axis=1)>1e-3]
        if len(bad):
            face[bad]=face[k];bary[bad]=bary[k];repaired+=len(bad)
            for h in bad:binding['uv'][sf[h//3],h%3]=bary[h]@atlas['targetUv'][face[h]]
    report['estimatedAliasCornersReconciled']=int(repaired)
    # Keep actual chart addresses separately from the common physical seam.
    binding['skinRenderFace']=np.full((len(t),3),-1,int)
    binding['skinRenderBary']=np.zeros((len(t),3,3))
    binding['skinRenderFace'][sf]=face.reshape(-1,3)
    binding['skinRenderBary'][sf]=bary.reshape(-1,3,3)
    covered=binding.pop('skinMappedCorner')
    # Native body geometry is not the full UV evidence: donor-backed regions
    # belong to the saved correspondence too. Never move them as estimates.
    from body_uv_provenance import trusted_points
    full_map=trusted_points(atlas,face,bary)
    mapped_trusted=trusted.copy() if full_map is None or row['mode']!='off' else trusted|(covered&full_map)
    binding['mappedUvBackedCorner']=np.zeros(t.shape,bool);binding['mappedUvBackedCorner'][sf]=mapped_trusted.reshape(-1,3)
    report['fullMapUvProvenanceAvailable']=full_map is not None
    report['additionalFullMapUvCornersRetained']=int((mapped_trusted&~trusted).sum())
    sc,_=patches(atlas['mappedPosition'][bt],normals(atlas['mappedPosition'],bt)[bt],bt)
    target_position=atlas['nativeTargetPosition'] if row['mode']=='off' and 'nativeTargetPosition' in atlas else atlas['targetPosition']
    target_normal=atlas['nativeTargetNormal'] if row['mode']=='off' and 'nativeTargetNormal' in atlas else atlas['targetNormal']
    tc,_=patches(target_position[bt],target_normal,bt)
    face,bary,records=geometry_addresses(vertices,face,bary,atlas,sc,tc,binding,mesh.get('flatPosition',mesh['position']),trusted)
    if row['mode']=='off' and full_map is not None:
        from skin_correspondence_extension import extend
        face,bary,changed,extension=extend(mesh,analysis,atlas,binding,vertices,face,bary,tc,mapped_trusted)
        report['estimatedPhysicalSkinCorrespondence']=extension
        if changed.any():
            render_face=binding['skinRenderFace'][sf].copy();render_bary=binding['skinRenderBary'][sf].copy()
            render_face.ravel()[changed]=face[changed];render_bary.reshape(-1,3)[changed]=bary[changed]
            binding['skinRenderFace'][sf]=render_face;binding['skinRenderBary'][sf]=render_bary
            uv=binding['uv'][sf].copy();uv.reshape(-1,2)[changed]=np.einsum('ni,nij->nj',bary[changed],atlas['targetUv'][face[changed]]);binding['uv'][sf]=uv
    source=evaluate(sc,face,bary);target=evaluate(tc,face,bary)
    ids=np.unique(vertices)
    for v,hits in groups:
        k=hits[0]
        binding['sourceAnchor'][v]=source[hits].mean(0)
        binding['targetAnchor'][v]=binding['effectiveTargetAnchor'][v]=target[hits].mean(0)
        binding['bodyFace'][v]=face[k];binding['bodyBary'][v]=bary[k]
        binding['uvBackedVertex'][v]=bool(covered[hits].any())
    rotations=body_rotations(atlas['mappedPosition'],target_position,bt)
    binding['bodyRotation'][ids]=project_rotation(np.einsum('ni,nijk->njk',binding['bodyBary'][ids],rotations[bt[binding['bodyFace'][ids]]]))
    offset=np.zeros_like(mesh['position'])
    if row['mode']!='off':
        rawc=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourcePosition'][mesh['sourceFace']])
        raw=np.zeros_like(offset);count=np.zeros(len(raw));np.add.at(raw,t.ravel(),rawc.reshape(-1,3));np.add.at(count,t.ravel(),1);raw/=np.maximum(count,1)[:,None]
        offset=raw-binding['sourceAnchor']
        if row['mode']=='broad':
            from scipy.sparse.csgraph import connected_components
            from scipy.spatial import cKDTree
            from garment_broad_field import local_quadratic,preserve_affine_moments
            from garment_broad_field import interpolate_native_gaps
            skin_t=t[sf];index=np.full(len(raw),-1,int);index[ids]=np.arange(len(ids));n=np.zeros_like(raw);n[ids]=normals(raw[ids],index[skin_t])
            L,mass=operator(raw,skin_t);_,component=connected_components(L)
            known=np.zeros(len(raw),bool)
            np.logical_or.at(known,vertices,covered)
            filled=interpolate_native_gaps(raw,skin_t,offset,known,ids)
            all_known=np.zeros(len(raw),bool);all_known[ids]=True
            smooth,_=local_quadratic(raw,filled,all_known,component,n,mass,ids,radius_mm=row.get('radiusMm',30.))
            smooth=preserve_affine_moments(raw,filled,smooth,all_known,component,mass,ids)
            _,mirror=cKDTree(raw[ids]).query(raw[ids]*[-1,1,1]);mirror=ids[mirror];matched=np.linalg.norm(raw[mirror]-raw[ids]*[-1,1,1],axis=1)<.01
            before=smooth.copy();smooth[ids[matched]]=.5*(before[ids[matched]]+before[mirror[matched]]*[-1,1,1]);smooth[ids[abs(raw[ids,0])<1e-4],0]=0
            offset=smooth
    binding['offsetSourcePosition'][ids]=binding['sourceAnchor'][ids]+offset[ids]
    # Removing authored skin relief must carry adjacent clothing with it.
    # These are source-topological neighbours; no anatomical region masks.
    if row['mode']=='off' and analysis.get('bodyRelativeFace'):
        from scipy.sparse import diags
        from scipy.sparse.linalg import spsolve
        cloth=np.unique(t[np.asarray(analysis['bodyRelativeFace'],int)]);free=np.setdiff1d(cloth,ids)
        active=np.r_[np.asarray(analysis['bodyRelativeFace'],int),sf]
        L,mass=operator(mesh['position'],t[active])
        Q=diags(mass)+60.**2*L
        delta=np.zeros_like(offset);delta[ids]=binding['effectiveTargetAnchor'][ids]-original_initial[ids]
        if len(free):
            delta[free]=spsolve(Q[free][:,free].tocsc(),-Q[free][:,ids]@delta[ids])
            binding['effectiveTargetAnchor'][free]+=delta[free]
        report['skinReliefClothPropagationVertices']=len(free)
    uv=binding['uv'][sf].copy();render_face=binding['skinRenderFace'][sf].copy();render_bary=binding['skinRenderBary'][sf].copy()
    changed=covered&np.any(np.abs(uv.reshape(-1,2)-chart_uv)>1e-10,axis=1)
    uv.reshape(-1,2)[covered]=chart_uv[covered]
    render_face.reshape(-1)[covered]=chart_face[covered]
    render_bary.reshape(-1,3)[covered]=chart_bary[covered]
    binding['uv'][sf]=uv;binding['skinRenderFace'][sf]=render_face;binding['skinRenderBary'][sf]=render_bary
    report.update(validTextureChartCornersPreserved=int(covered.sum()),physicalAliasTextureOverridesPrevented=int(changed.sum()))
    report.update(fixedUvVertices=int(binding['uvBackedVertex'].sum()),uvConflictVertices=[],mappedGeometryCorners=int(covered.sum()),estimatedSkinUvCorners=int((~covered).sum()),completedMapAliases=records,geometryMappingAuthority='Registered AF/vanilla physical correspondence; independent per-corner render charts')
    return binding,report
