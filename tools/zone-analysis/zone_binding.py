"""Experimental zone bindings with source-proven geometric UV seam addresses.

The published runtime binder remains untouched. Distinct material UV corners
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


def lookup(uv,query,surface,tolerance=1e-3):
    """UV triangle lookup rejects overlapping islands with different targets."""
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


def reconcile_seams(vertex,known,source,target,body_face,body_bary,atlas,controls,source_face=None,source_bary=None):
    """Only reconcile source-identical UV aliases on a common target simplex."""
    records=[];tri=atlas['bodyTriangles'];mapped=atlas['mappedPosition']
    for v in np.unique(vertex[known]):
        hits=np.flatnonzero((vertex==v)&known)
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


def bind(mesh,analysis,atlas,uv_convention='identity',region_override=None):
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
    for label in np.unique(corner_region):
        ids=np.flatnonzero(corner_region==label);fs=np.flatnonzero((source_region==label)&atlas['sourceUvValid']);ft=np.flatnonzero(body_region==label)
        if not len(fs):continue
        f,b,ambs=lookup(atlas['sourceUv'][fs],query[ids],sv[st[fs]]);g,c,ambt=lookup(atlas['alignedUv'][ft],query[ids],bv[bt[ft]])
        ambiguous.extend(ids[np.unique(np.r_[ambs,ambt].astype(int))].tolist());ok=(f>=0)&(g>=0);k=ids[ok];known[k]=True
        corner_sf[k]=fs[f[ok]];corner_bf[k]=ft[g[ok]];corner_sb[k]=b[ok];corner_bb[k]=c[ok]
        sa[k]=np.einsum('ni,nij->nj',b[ok],sv[st[fs[f[ok]]]]);ta[k]=evaluate(controls,ft[g[ok]],c[ok])
    seams=reconcile_seams(corner_vertex,known,sa,ta,corner_bf,corner_bb,atlas,controls,corner_sf,corner_sb)
    fixed=np.zeros(len(p),bool);conflicts=[]
    for vertex in np.unique(corner_vertex[known]):
        hits=np.flatnonzero((corner_vertex==vertex)&known)
        if max(np.linalg.norm(sa[hits]-sa[hits[0]],axis=1).max(),np.linalg.norm(ta[hits]-ta[hits[0]],axis=1).max())>1e-3:conflicts.append(int(vertex));continue
        k=hits[0];fixed[vertex]=True;anchor[vertex]=sa[k];target[vertex]=ta[k];sf[vertex]=corner_sf[k];sb[vertex]=corner_sb[k];bf[vertex]=corner_bf[k];bb[vertex]=corner_bb[k]
    L,mass=operator(p,t);Q=diags(mass)+18.**2*L;free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed);delta=target-anchor;smoothed=delta.copy()
    if len(free):smoothed[free]=spsolve(Q[free][:,free].tocsc(),mass[free,None]*delta[free]-Q[free][:,pins]@delta[pins])
    effective=anchor+smoothed;effective[fixed]=target[fixed]
    field=body_rotations(bv,av,bt);R=project_rotation(np.einsum('ni,nijk->njk',bb,field[bt[bf]]))
    uv=mesh['uv'].copy()
    uv_corners=uv[skinfaces].reshape(-1,2).copy();uv_corners[known]=np.einsum('ni,nij->nj',corner_bb[known],atlas['targetUv'][corner_bf[known]]);uv[skinfaces]=uv_corners.reshape(-1,3,2)
    return dict(sourceAnchor=anchor,targetAnchor=target,effectiveTargetAnchor=effective,bodyRotation=R,uvBackedVertex=fixed,sourceFace=sf,sourceBary=sb,bodyFace=bf,bodyBary=bb,uv=uv),dict(fixedUvVertices=int(fixed.sum()),uvConflictVertices=conflicts,ambiguousUvCorners=ambiguous,uvConvention=uv_convention,reconciledSeams=seams)


