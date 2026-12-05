"""Experimental zone bindings with source-proven geometric UV seam addresses.

Distinct material UV corners
are retained; a shared geometric seam gets one address on its common AF edge.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from compare_af_bases import closest_surface
from reference_surface import patches,evaluate
from garment_geometry import operator,body_rotations,project_rotation
from garment_analysis import digest
from mesh_corner_groups import corner_groups


def skin_interface_blend(atlas,points,inner_mm=2.,outer_mm=20.):
    """Compact transition at interfaces between shared body regions."""
    if 'sourceInterfaceEdges' in atlas:
        segment=atlas['sourceInterfaceEdges']
    else:
        t=atlas['bodyTriangles'];p=atlas['targetPosition'];_,region=np.unique(atlas['bodyRegion'],return_inverse=True)
        if len(np.unique(region))<2:return np.zeros(len(points))
        _,first,weld=np.unique(np.rint(p*1e4).astype(np.int64),axis=0,return_index=True,return_inverse=True)
        edges=np.sort(weld[t][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        unique,inv=np.unique(edges,axis=0,return_inverse=True);labels=np.repeat(region,3)
        low=np.full(len(unique),region.max()+1,int);high=np.full(len(unique),-1,int)
        np.minimum.at(low,inv,labels);np.maximum.at(high,inv,labels)
        seam=unique[low!=high]
        if not len(seam):return np.zeros(len(points))
        segment=p[first[seam]]
    if not len(segment):return np.zeros(len(points))
    a=segment[:,0];edge=segment[:,1]-a;length=np.maximum((edge*edge).sum(1),1e-20)
    distance=[]
    for start in range(0,len(points),512):
        delta=points[start:start+512,None]-a
        u=np.clip(np.einsum('nsi,si->ns',delta,edge)/length,0,1)
        distance.extend(np.linalg.norm(delta-u[:,:,None]*edge,axis=2).min(1))
    u=np.clip((np.asarray(distance)-inner_mm)/(outer_mm-inner_mm),0,1)
    return 1-u*u*(3-2*u)


def lookup(uv,query,surface,tolerance=1e-3):
    """UV triangle lookup rejects overlapping islands with different targets."""
    # Incident corners often repeat the exact chart address. Resolve it once,
    # then restore every corner, including each overlap rejection. Geometry
    # aliases with different chart coordinates remain distinct queries.
    if len(query)>=64:
        unique,inverse=np.unique(query,axis=0,return_inverse=True)
        if len(unique)<len(query):
            face,bary,ambiguous=lookup(uv,unique,surface,tolerance)
            return face[inverse],bary[inverse],np.flatnonzero(np.isin(inverse,ambiguous)).tolist()
    a,b=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0];det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    low=np.floor(uv.min(1)*128).astype(int);high=np.floor(uv.max(1)*128).astype(int);bins={}
    for f in np.flatnonzero(abs(det)>1e-13):
        for x in range(low[f,0],high[f,0]+1):
            for y in range(low[f,1],high[f,1]+1):bins.setdefault((x,y),[]).append(f)
    face=np.full(len(query),-1,int);bary=np.zeros((len(query),3));ambiguous=[]
    for i,point in enumerate(query):
        ids=np.array(bins.get(tuple(np.floor(point*128).astype(int)),[]),int)
        if not len(ids):continue
        d=point-uv[ids,0];u=(d[:,0]*b[ids,1]-d[:,1]*b[ids,0])/det[ids];v=(a[ids,0]*d[:,1]-a[ids,1]*d[:,0])/det[ids];bc=np.c_[1-u-v,u,v];valid=bc.min(1)>=-1e-7
        ids=ids[valid];bc=bc[valid]
        if not len(ids):continue
        bc=np.maximum(bc,0);bc/=bc.sum(1)[:,None];points=np.einsum('ni,nij->nj',bc,surface[ids])
        if np.linalg.norm(points-points[0],axis=1).max()>tolerance:ambiguous.append(i);continue
        k=np.argmax(bc.min(1));face[i]=ids[k];bary[i]=bc[k]
    return face,bary,ambiguous


def skin_uv(uv,positions,convention):
    if convention=='identity':return uv
    if convention!='ffxiv-mirrored-skin':raise ValueError('Unknown explicit UV convention')
    result=uv.copy();u=np.mod(uv[...,0],1.);side=positions.mean(1)[:,0]>1e-2
    result[...,0]=np.where(side[:,None],.5+u/2,.5-u/2);return result


def boundary_lookup(uv,query,surface,face,bary,ambiguous,max_distance=2e-3):
    """Recover small chart-boundary misses, without making geometric pins.

    Native half-precision UVs and the registered atlas boundary do not coincide
    exactly. A geometric vertex address cannot choose a render chart: aliases
    at one physical seam deliberately have different texture coordinates.
    Keep that choice per corner in UV space. Never override an overlap rejection
    or bridge a gap larger than the capture radius or a quarter of a local edge.
    """
    result=face.copy();weights=bary.copy()
    missing=np.flatnonzero((face<0)&~np.isin(np.arange(len(face)),ambiguous))
    a,b=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
    valid=np.flatnonzero(abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])>1e-13)
    if not len(missing) or not len(valid):return result,weights,[]
    distance,nearest,bc=closest_surface(np.pad(query[missing],((0,0),(0,1))),np.pad(uv[valid],((0,0),(0,0),(0,1))))
    nearest=valid[nearest]
    edge=np.linalg.norm(uv[nearest]-uv[nearest][:,[1,2,0]],axis=2).min(1)
    keep=distance<=np.minimum(max_distance,.25*edge)
    ids=missing[keep];snapped=np.einsum('ni,nij->nj',bc[keep],uv[nearest[keep]])
    # Snapping may land on overlapping boundaries. Run the same ambiguity
    # check as an interior hit instead of trusting nearest-triangle tie order.
    resolved,rb,_=lookup(uv,snapped,surface)
    accepted=resolved>=0;ids=ids[accepted]
    result[ids]=resolved[accepted];weights[ids]=rb[accepted]
    return result,weights,ids.tolist()


def reconcile_seams(vertex,known,source,target,body_face,body_bary,atlas,controls,source_face=None,source_bary=None):
    """Only reconcile source-identical UV aliases on a common target simplex."""
    records=[];tri=atlas['bodyTriangles'];mapped=atlas['mappedPosition']
    for v,hits in corner_groups(vertex,known):
        if len(hits)<2 or np.linalg.norm(target[hits]-target[hits[0]],axis=1).max()<=1e-3:continue
        source_spread=float(np.linalg.norm(source[hits]-source[hits[0]],axis=1).max());source_fix=None
        if source_spread>1e-3:
            if source_face is None or source_bary is None:continue
            st=atlas['sourceTriangles'];sv=atlas['sourcePosition'];sfs=source_face[hits];shared=sorted(set.intersection(*(set(map(int,st[f])) for f in sfs)))
            if len(shared) not in (1,2):continue
            centre=source[hits].mean(0)
            if len(shared)==1:sw=np.ones(1)
            else:
                a,b=sv[shared];e=b-a;s=float(np.clip((centre-a)@e/max(float(e@e),1e-20),0,1));sw=np.array([1-s,s])
            sp=sw@sv[shared];sscale=np.linalg.norm(sv[st[sfs]]-sv[st[sfs]][:,[1,2,0]],axis=2).max()
            near_shared=all(source_bary[h,np.isin(st[f],shared)].sum()>=source_bary[h,~np.isin(st[f],shared)].max(initial=0) for h,f in zip(hits,sfs))
            if np.linalg.norm(source[hits]-sp,axis=1).max()>.5*sscale or not near_shared:continue
            sbc=np.zeros((len(hits),3))
            for row,f in enumerate(sfs):
                for j,w in zip(shared,sw):sbc[row,np.flatnonzero(st[f]==j)[0]]=w
            source_fix=(sp,sbc)
        fs=body_face[hits];common=sorted(set.intersection(*(set(map(int,tri[f])) for f in fs)))
        if len(common) not in (1,2):continue
        point=source[hits[0]] if source_fix is None else source_fix[0]
        if len(common)==1:weights=np.ones(1)
        else:
            a,b=mapped[common];edge=b-a;s=float(np.clip((point-a)@edge/max(float(edge@edge),1e-20),0,1));weights=np.array([1-s,s])
        mapped_point=weights@mapped[common];scale=np.linalg.norm(mapped[tri[fs]]-mapped[tri[fs]][:,[1,2,0]],axis=2).max()
        # A remote shared vertex is not evidence of a seam correspondence.
        distance=float(np.linalg.norm(mapped_point-point))
        near_common=all(body_bary[h,np.isin(tri[f],common)].sum()>=body_bary[h,~np.isin(tri[f],common)].max(initial=0) for h,f in zip(hits,fs))
        if distance>.5*scale or not near_common:continue
        bc=np.zeros((len(hits),3))
        for row,f in enumerate(fs):
            for j,w in zip(common,weights):bc[row,np.flatnonzero(tri[f]==j)[0]]=w
        positions=evaluate(controls,fs,bc)
        if np.linalg.norm(positions-positions[0],axis=1).max()>1e-6:continue
        old=target[hits].copy();target[hits]=positions[0];body_bary[hits]=bc
        if source_fix is not None:source[hits]=source_fix[0];source_bary[hits]=source_fix[1]
        records.append(dict(vertex=int(v),commonBodyVertices=common,sourceSpreadBeforeMm=source_spread,sourceSeamDistanceMm=distance,maximumTargetCorrectionMm=float(np.linalg.norm(old-positions[0],axis=1).max()),textureCornersRetained=True))
    return records


def _bind_charts(mesh,analysis,atlas,uv_convention='identity',region_override=None):
    from garment_pipeline import validate_analysis_mesh
    validate_analysis_mesh(mesh,analysis)
    p=mesh['position'];t=mesh['triangles'];sv=atlas['sourcePosition'];st=atlas['sourceTriangles'];bv=atlas['mappedPosition'];bt=atlas['bodyTriangles'];av=atlas['targetPosition']
    source_region=atlas['sourceRegion'];body_region=atlas['bodyRegion']
    _,sf,sb=closest_surface(p,sv[st]);anchor=np.einsum('ni,nij->nj',sb,sv[st[sf]]);region=source_region[sf]
    if region_override is not None:region=np.full(len(p),region_override)
    bf=np.zeros(len(p),int);bb=np.zeros((len(p),3))
    for label in np.unique(region):
        ids=np.flatnonzero(region==label);faces=np.flatnonzero(body_region==label)
        if not len(faces):raise ValueError('Body atlas has no target region '+str(label))
        _,f,b=closest_surface(anchor[ids],bv[bt[faces]]);bf[ids]=faces[f];bb[ids]=b
    controls,_=patches(av[bt],atlas['targetNormal'],bt);target=evaluate(controls,bf,bb)
    # Gear material-corner UVs are already interpolated from native lineage.
    skinfaces=np.asarray(analysis['skinFace'],int);corner_vertex=t[skinfaces].ravel()
    if 'sourceUv' not in mesh or 'sourcePosition' not in mesh:raise ValueError('Binding requires native source UV and lineage arrays from reconstruction')
    native_uv=skin_uv(mesh['sourceUv'],mesh['sourcePosition'],uv_convention)
    query=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'][skinfaces],native_uv[mesh['sourceFace'][skinfaces]]).reshape(-1,2)
    corner_region=region[corner_vertex];known=np.zeros(len(query),bool);sa=np.full((len(query),3),np.nan);ta=sa.copy();corner_sf=np.full(len(query),-1,int);corner_bf=corner_sf.copy();corner_sb=np.zeros((len(query),3));corner_bb=corner_sb.copy();ambiguous=[]
    texture_face=np.full(len(query),-1,int);texture_bary=np.zeros((len(query),3));boundary_corners=[]
    for label in np.unique(corner_region):
        ids=np.flatnonzero(corner_region==label);fs=np.flatnonzero((source_region==label)&atlas['sourceUvValid']);ft=np.flatnonzero(body_region==label)
        f,b,ambs=lookup(atlas['sourceUv'][fs],query[ids],sv[st[fs]]);g,c,ambt=lookup(atlas['alignedUv'][ft],query[ids],bv[bt[ft]])
        tg,tc,recovered=boundary_lookup(atlas['alignedUv'][ft],query[ids],bv[bt[ft]],g,c,ambt)
        texture_ids=ids[tg>=0];texture_face[texture_ids]=ft[tg[tg>=0]];texture_bary[texture_ids]=tc[tg>=0]
        boundary_corners.extend(ids[recovered].tolist())
        ambiguous.extend(ids[np.unique(np.r_[ambs,ambt].astype(int))].tolist());ok=(f>=0)&(g>=0);k=ids[ok];known[k]=True
        corner_sf[k]=fs[f[ok]];corner_bf[k]=ft[g[ok]];corner_sb[k]=b[ok];corner_bb[k]=c[ok]
        sa[k]=np.einsum('ni,nij->nj',b[ok],sv[st[fs[f[ok]]]]);ta[k]=evaluate(controls,ft[g[ok]],c[ok])
    # A shared waist vertex can belong to both body regions. Its arbitrary
    # closest-face tie must not choose the UV domain for every incident face.
    # Use the interior of each skin face to select its texture region instead.
    texture_region=corner_region.copy()
    mixed_region=np.flatnonzero(np.any(corner_region.reshape(-1,3)!=corner_region.reshape(-1,3)[:,:1],axis=1))
    if len(mixed_region):
        _,skin_source_face,_=closest_surface(p[t[skinfaces[mixed_region]]].mean(1),sv[st])
        texture_region.reshape(-1,3)[mixed_region]=source_region[skin_source_face,None]
    regional_chart=texture_region!=corner_region
    for label in np.unique(texture_region[regional_chart]):
        ids=np.flatnonzero(regional_chart&(texture_region==label));ft=np.flatnonzero(body_region==label)
        g,c,ambt=lookup(atlas['alignedUv'][ft],query[ids],bv[bt[ft]])
        tg,tc,recovered=boundary_lookup(atlas['alignedUv'][ft],query[ids],bv[bt[ft]],g,c,ambt)
        texture_face[ids]=-1;texture_bary[ids]=0
        texture_ids=ids[tg>=0];texture_face[texture_ids]=ft[tg[tg>=0]];texture_bary[texture_ids]=tc[tg>=0]
        boundary_corners.extend(ids[recovered].tolist())
    # A native body material identifies its UV domain. For example, a shared
    # male-source glove retains male UVs after its geometry is transformed to
    # the canonical female space. Query that original body first; female UV
    # coverage must not capture arbitrary interior points of a male chart.
    from source_skin_domains import register as register_source_skin
    registration=register_source_skin(mesh,skinfaces,query,corner_vertex,lookup,uv_convention)
    if registration is not None:
        active=registration['active'];known[active]=False;texture_face[active]=-1;texture_bary[active]=0.
        ambiguous=[i for i in ambiguous if not active[i]]
        for label in np.unique(corner_region[registration['valid']]):
            ids=np.flatnonzero(registration['valid']&(corner_region==label));fs=np.flatnonzero(source_region==label);ft=np.flatnonzero(body_region==label);points=registration['points'][ids]
            _,f,b=closest_surface(points,sv[st[fs]]);_,g,c=closest_surface(points,bv[bt[ft]])
            known[ids]=True;corner_sf[ids]=fs[f];corner_sb[ids]=b;corner_bf[ids]=ft[g];corner_bb[ids]=c
            sa[ids]=np.einsum('ni,nij->nj',b,sv[st[fs[f]]]);ta[ids]=evaluate(controls,ft[g],c)
            texture_face[ids]=ft[g];texture_bary[ids]=c
    rejected_source_aliases=[];rejected_nonlocal=[]
    for vertex,hits in corner_groups(corner_vertex,known):
        if len(hits)<2:continue
        distance=np.linalg.norm(sa[hits]-p[vertex],axis=1);k=hits[distance.argmin()]
        local=sv[st[corner_sf[hits]]];scale=np.linalg.norm(local-local[:,[1,2,0]],axis=2).max(1)
        remote=hits[distance>distance.min()+np.maximum(10.,2*scale)]
        if not len(remote):continue
        known[remote]=False;texture_face[remote]=corner_bf[k];texture_bary[remote]=corner_bb[k]
        rejected_source_aliases.extend(remote.tolist())
    if rejected_source_aliases:
        # A disproven corner chart also invalidates interpolation through its
        # native face. Closure UVs can span unrelated anatomy. Keep the valid
        # native corner addresses; estimate only generated/suspect corners.
        parents=mesh['sourceFace'][skinfaces]
        invalid_parents=np.unique(parents[np.asarray(rejected_source_aliases)//3])
        suspect=np.isin(parents,invalid_parents).repeat(3)
        native_corner=mesh['sourceBarycentric'][skinfaces].max(2).ravel()>1-1e-8
        candidates=np.flatnonzero(suspect&known)
        invalid=~native_corner[candidates]
        if len(candidates):
            local=sv[st[corner_sf[candidates]]];scale=np.linalg.norm(local-local[:,[1,2,0]],axis=2).max(1)
            geometry_distance=np.linalg.norm(p[corner_vertex[candidates]]-anchor[corner_vertex[candidates]],axis=1)
            invalid|=np.linalg.norm(sa[candidates]-p[corner_vertex[candidates]],axis=1)>geometry_distance+np.maximum(10.,2*scale)
        rejected_nonlocal=candidates[invalid].tolist()
        rejected=np.unique(np.r_[rejected_source_aliases,rejected_nonlocal]).astype(int)
        known[rejected]=False;texture_face[rejected]=-1;texture_bary[rejected]=0.
    seams=reconcile_seams(corner_vertex,known,sa,ta,corner_bf,corner_bb,atlas,controls,corner_sf,corner_sb)
    fixed=np.zeros(len(p),bool);conflicts=[]
    for vertex,hits in corner_groups(corner_vertex,known):
        if max(np.linalg.norm(sa[hits]-sa[hits[0]],axis=1).max(),np.linalg.norm(ta[hits]-ta[hits[0]],axis=1).max())>1e-3:conflicts.append(int(vertex));continue
        k=hits[0];fixed[vertex]=True;anchor[vertex]=sa[k];target[vertex]=ta[k];sf[vertex]=corner_sf[k];sb[vertex]=corner_sb[k];bf[vertex]=corner_bf[k];bb[vertex]=corner_bb[k]
    canonical=np.zeros(len(p),bool)
    if 'sourceInterfaceEdges' in atlas:
        # The shared native body cut has a common rest shape. Its physical
        # identity is stronger evidence than a garment-specific UV chart or
        # scaffold, but it may sit off the cleaned wrapping reference.
        raw_corner=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourcePosition'][mesh['sourceFace']])
        raw=np.zeros_like(p);count=np.zeros(len(p));np.add.at(raw,t.ravel(),raw_corner.reshape(-1,3));np.add.at(count,t.ravel(),1);raw/=np.maximum(count,1)[:,None]
        skin_vertices=np.unique(corner_vertex)
        ids=skin_vertices[skin_interface_blend(atlas,raw[skin_vertices],.001,.002)>1-1e-12]
        if len(ids):
            _,sf[ids],sb[ids]=closest_surface(raw[ids],sv[st]);anchor[ids]=np.einsum('ni,nij->nj',sb[ids],sv[st[sf[ids]]])
            for label in np.unique(source_region[sf[ids]]):
                selected=ids[source_region[sf[ids]]==label];faces=np.flatnonzero(body_region==label)
                _,f,b=closest_surface(anchor[selected],bv[bt[faces]]);bf[selected]=faces[f];bb[selected]=b
            target[ids]=evaluate(controls,bf[ids],bb[ids])
            centre=ids[abs(raw[ids,0])<1e-4];target[centre,0]=0.
            canonical[ids]=True;fixed[ids]=True
    L,mass=operator(p,t);Q=diags(mass)+18.**2*L;free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed);delta=target-anchor;smoothed=delta.copy()
    if len(free):smoothed[free]=spsolve(Q[free][:,free].tocsc(),mass[free,None]*delta[free]-Q[free][:,pins]@delta[pins])
    effective=anchor+smoothed;effective[fixed]=target[fixed]
    # Independent garment smoothing must agree where body regions join. Use
    # the body address at those interfaces, with a compact, smooth transition
    # through adjacent skin. Preserve authored offsets and body rotation.
    skin_vertices=np.unique(corner_vertex);interface=skin_interface_blend(atlas,p[skin_vertices] if 'sourceInterfaceEdges' in atlas else target[skin_vertices])
    interface[canonical[skin_vertices]]=1.
    effective[skin_vertices]+=(target[skin_vertices]-effective[skin_vertices])*interface[:,None]
    field=body_rotations(bv,av,bt);R=project_rotation(np.einsum('ni,nijk->njk',bb,field[bt[bf]]))
    uv=mesh['uv'].copy()
    # Every skin corner changes to the AF material. Missing donor coverage may
    # estimate its body address, but must never leave UVs in the vanilla atlas.
    uv_corners=np.einsum('ni,nij->nj',bb[corner_vertex],atlas['targetUv'][bf[corner_vertex]])
    uv_corners[known]=np.einsum('ni,nij->nj',corner_bb[known],atlas['targetUv'][corner_bf[known]])
    cut=canonical[corner_vertex]
    uv_corners[cut]=np.einsum('ni,nij->nj',bb[corner_vertex[cut]],atlas['targetUv'][bf[corner_vertex[cut]]])
    # Physical pins (including waist cuts) share a position, never a texture
    # chart. Exact and recovered per-corner chart addresses take precedence.
    textured=(texture_face>=0)&(~known|cut|regional_chart)
    uv_corners[textured]=np.einsum('ni,nij->nj',texture_bary[textured],atlas['targetUv'][texture_face[textured]])
    uv[skinfaces]=uv_corners.reshape(-1,3,2)
    offset_source=p.copy()
    if canonical.any():offset_source[canonical]=raw[canonical]
    if 'sourceInterfaceEdges' in atlas and 'sourceRestTriangles' in atlas and len(atlas['sourceRestTriangles']):
        # A shared source strip supplies the same slope on either side of a
        # body cut. Preserve the garment's native deviation from that strip;
        # remove only the independently reconstructed scaffold deviation.
        ids=skin_vertices[interface>0]
        if len(ids):
            rest=atlas['sourceRestTriangles'];_,f,b=closest_surface(raw[ids],rest)
            from reference_surface import weld
            _,rest_tri=weld(rest);shared,_=patches(rest,atlas['sourceRestNormals'],rest_tri)
            flat=np.einsum('ni,nij->nj',b,rest[f]);common=evaluate(shared,f,b)+(raw[ids]-flat)
            alpha=interface[interface>0]
            if 'nativeTargetPosition' in atlas:
                # At a cross-item skin join use the selected body's actual
                # surface, not its underwear-neutralized fitting envelope.
                # Keep only the garment's native deviation from the original
                # body; a vanilla-to-clean-envelope offset is not garment relief.
                native_controls,_=patches(atlas['nativeTargetPosition'][bt],atlas['nativeTargetNormal'],bt)
                native_target=evaluate(native_controls,bf[ids],bb[ids])
                native_target[canonical[ids]&(abs(raw[ids,0])<1e-4),0]=0.
                effective[ids]+=alpha[:,None]*(native_target-effective[ids])
                offset_source[ids]=p[ids]+alpha[:,None]*(anchor[ids]+raw[ids]-flat-p[ids])
            else:
                offset_source[ids]=p[ids]+alpha[:,None]*(common-p[ids])
    centre=np.flatnonzero(canonical&(abs(offset_source[:,0])<1e-4))
    if len(centre):
        residual=np.einsum('nij,nj->ni',R[centre],offset_source[centre]-anchor[centre]);residual[:,0]=0.
        offset_source[centre]=anchor[centre]+np.einsum('nji,nj->ni',R[centre],residual)
    skin_blend=np.zeros(len(p));skin_blend[skin_vertices]=interface
    source_uv_backed=np.zeros(t.shape,bool);source_uv_backed[skinfaces]=known.reshape(-1,3)
    report=dict(fixedUvVertices=int(fixed.sum()),uvConflictVertices=conflicts,ambiguousUvCorners=ambiguous,uvConvention=uv_convention,reconciledSeams=seams,rejectedRemoteSourceUvCorners=int(len(rejected_source_aliases)+len(rejected_nonlocal)),estimatedSkinUvCorners=int((~known).sum()),canonicalBodyCutVertices=int(canonical.sum()),recoveredUvBoundaryCorners=boundary_corners,estimatedTextureCorners=int((texture_face<0).sum()),skinUvPolicy='Per-corner AF texture charts, including bounded UV boundary recovery; physical body cuts never merge render chart addresses')
    if registration is not None:report['sourceSkinUvRegistration']=registration['report']
    return dict(sourceAnchor=anchor,targetAnchor=target,effectiveTargetAnchor=effective,bodyRotation=R,uvBackedVertex=fixed,sourceFace=sf,sourceBary=sb,bodyFace=bf,bodyBary=bb,uv=uv,offsetSourcePosition=offset_source,skinMappedCorner=(texture_face>=0),sourceUvBackedCorner=source_uv_backed,canonicalBodyCutVertex=canonical,skinInterfaceBlend=skin_blend),report


def bind(mesh,analysis,atlas,uv_convention='identity',region_override=None):
    from array_archive import cache_arrays
    atlas=cache_arrays(atlas)
    from garment_surface_domains import native_skin_parts
    native,domains=native_skin_parts(mesh,analysis['skinFace'],atlas)
    mapped=dict(analysis,skinFace=np.setdiff1d(analysis['skinFace'],native).tolist())
    binding,report=_bind_charts(mesh,mapped,atlas,uv_convention,region_override)
    from garment_skin_mapping import apply
    binding,report=apply(mesh,mapped,atlas,binding,report)
    binding['nativeSkinFace']=np.zeros(len(mesh['triangles']),bool);binding['nativeSkinFace'][native]=True
    if len(native):
        from garment_geometry import project_rotation
        parts=mesh['sourceMesh'][mesh['sourceFace'][native]]
        for part in np.unique(parts):
            vertices=np.unique(mesh['triangles'][native[parts==part]])
            p=mesh['position'][vertices];anchor=binding['sourceAnchor'][vertices]
            rotation=project_rotation(binding['bodyRotation'][vertices].mean(0)[None])[0]
            shift=(binding['effectiveTargetAnchor'][vertices]-anchor).mean(0)
            centre=p.mean(0);target=(p-centre)@rotation.T+centre+shift
            binding['bodyRotation'][vertices]=rotation
            binding['effectiveTargetAnchor'][vertices]=target-np.einsum('ij,nj->ni',rotation,binding['offsetSourcePosition'][vertices]-anchor)
            binding['uvBackedVertex'][vertices]=True
        binding['uv'][native]=mesh['uv'][native]
    report['nativeSkinDomains']=domains
    # Skin mapping can reconcile chart aliases and replace the fitting-envelope
    # address with the actual selected body's surface. Validation must use the
    # final address and the same surface, rather than the preliminary lookup.
    target_normals=atlas['nativeTargetNormal'] if report.get('skinOffsetPolicy')=='off' and 'nativeTargetNormal' in atlas else atlas['targetNormal']
    binding['targetBodyNormal']=np.einsum('ni,nij->nj',binding['bodyBary'],target_normals[binding['bodyFace']])
    return binding,report
