"""One saved surface correspondence for skin geometry, motion and rendering."""
import json
from pathlib import Path
import numpy as np
from reference_surface import patches,evaluate
from clean_reference import normals
from garment_geometry import operator,body_rotations,project_rotation


def policy(mesh):
    registry=json.loads(Path(__file__).with_name('skin-offset-policy.json').read_text())
    key=str(np.asarray(mesh.get('sourceModelHash','')).item())
    row=registry['sources'].get(key,dict(mode=registry['default']))
    if row['mode'] not in ('off','broad','full'):raise ValueError('Unknown skin shaping policy')
    return row


def reconcile(vertex,face,bary,atlas,source_controls,target_controls,source_position=None):
    """Physical aliases share an AF edge; their render charts stay distinct."""
    bt=atlas['bodyTriangles'];mapped=atlas['mappedPosition']
    source=evaluate(source_controls,face,bary);target=evaluate(target_controls,face,bary);records=[]
    for v in np.unique(vertex):
        hits=np.flatnonzero(vertex==v)
        spread=max(np.linalg.norm(source[hits]-source[hits[0]],axis=1).max(),np.linalg.norm(target[hits]-target[hits[0]],axis=1).max())
        if spread<=1e-3:continue
        common=sorted(set.intersection(*(set(map(int,bt[f])) for f in face[hits])))
        if len(common) not in (1,2):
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
    # Keep actual chart addresses separately from the common physical seam.
    binding['skinRenderFace']=np.full((len(t),3),-1,int)
    binding['skinRenderBary']=np.zeros((len(t),3,3))
    binding['skinRenderFace'][sf]=face.reshape(-1,3)
    binding['skinRenderBary'][sf]=bary.reshape(-1,3,3)
    covered=binding.pop('skinMappedCorner')
    sc,_=patches(atlas['mappedPosition'][bt],normals(atlas['mappedPosition'],bt)[bt],bt)
    target_position=atlas['nativeTargetPosition'] if row['mode']=='off' and 'nativeTargetPosition' in atlas else atlas['targetPosition']
    target_normal=atlas['nativeTargetNormal'] if row['mode']=='off' and 'nativeTargetNormal' in atlas else atlas['targetNormal']
    tc,_=patches(target_position[bt],target_normal,bt)
    source,target,records=reconcile(vertices,face,bary,atlas,sc,tc,mesh['position'])
    ids=np.unique(vertices)
    for v in ids:
        hits=np.flatnonzero(vertices==v);k=hits[0]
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
            for v in ids:known[v]=covered[vertices==v].any()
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
    report.update(fixedUvVertices=int(binding['uvBackedVertex'].sum()),uvConflictVertices=[],mappedGeometryCorners=int(covered.sum()),estimatedSkinUvCorners=int((~covered).sum()),completedMapAliases=records,geometryMappingAuthority='Completed AF/vanilla surface map; render charts retained per corner')
    return binding,report
