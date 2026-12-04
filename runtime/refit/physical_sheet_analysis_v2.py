"""Infer behaviour once for proven precision-identical opposite render sheets.

Only the analysis view is reduced. Native render geometry and attributes survive.
"""
import copy
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree


def canonical_view(source, body, corner_weights, shaped):
    from zone_surfaces import recover
    from zone_native_shells import detect
    p = source.position[source.triangles]
    # Four float32 ULPs at native model magnitude, expressed in millimetres.
    tolerance = max(1e-7, float(np.spacing(np.float32(np.abs(p).max()/1000)))*4000)
    report = {'zones': [dict(sourceFaces=np.flatnonzero(~source.skin & ~shaped).tolist(), model='body-relative')]}
    evidence = detect(dict(sourcePosition=p, sourceWeights=corner_weights,
                           sourceMaterial=source.material), report, tolerance=tolerance)
    partner = evidence['partner']
    import itertools
    for a in np.flatnonzero(partner>np.arange(len(partner))):
        b=int(partner[a]);equivalent=False
        for order in itertools.permutations(range(3)):
            other=p[b,np.asarray(order)]
            scale=np.maximum(np.abs(p[a]),np.abs(other))/1000
            precision=np.maximum(np.spacing(scale.astype(np.float32)).astype(float)*4000,1e-9)
            if np.all(np.abs(p[a]-other)<=precision):equivalent=True;break
        if not equivalent:partner[a]=partner[b]=-1

    surface = recover(source)
    sheet = np.full(len(p), -1, int)
    for i, faces in enumerate(surface['sheets']): sheet[faces] = i
    adjacency = {}
    for a in np.flatnonzero(partner >= 0):
        b = partner[a]; x, y = int(sheet[a]), int(sheet[b])
        if min(x,y) < 0: continue
        adjacency.setdefault(x,set()).add(y); adjacency.setdefault(y,set()).add(x)
    keep = np.ones(len(p),bool); rejected = 0; components = 0
    body = np.asarray(body)
    bn = np.cross(body[:,1]-body[:,0],body[:,2]-body[:,0])
    bn /= np.maximum(np.linalg.norm(bn,axis=1)[:,None],1e-20)
    _, nearest = cKDTree(body.mean(1)).query(p.mean(1))
    score = surface['area'] * np.einsum('ij,ij->i',surface['normal'],bn[nearest])
    visited = set()
    for root in sorted(adjacency):
        if root in visited: continue
        color = {root:0}; queue=[root]; valid=True
        for x in queue:
            for y in adjacency[x]:
                if y in color:
                    if color[y] == color[x]: valid=False
                else: color[y]=1-color[x]; queue.append(y)
        visited.update(color)
        if not valid: rejected+=1; continue
        sums = [sum(float(score[surface['sheets'][x]].sum()) for x in color if color[x]==c) for c in (0,1)]
        selected = int(sums[1] > sums[0]); components+=1
        for a in np.flatnonzero(partner>=0):
            x=int(sheet[a])
            if x in color and color[x]!=selected: keep[a]=False
    ids=np.flatnonzero(keep); reverse=np.full(len(p),-1,int);reverse[ids]=np.arange(len(ids))
    alias=np.arange(len(p)); removed=np.flatnonzero(~keep);alias[removed]=partner[removed]
    if np.any(reverse[alias]<0): raise ValueError('Canonical sheet selection lost both sides')
    reduced=replace(source,**{name:getattr(source,name)[ids] for name in ('triangles','weights','face_mesh','face_first','skin','material')})
    return reduced, ids, alias, dict(pairedFaces=int((partner>=0).sum()),analysisFaces=len(ids),nativeFaces=len(p),removedAnalysisCopies=len(removed),components=components,ambiguousComponentsRetained=rejected,toleranceMm=tolerance,nativeGeometryModified=False)


def expand_report(report, ids, alias, source):
    from zone_surfaces import recover
    from itertools import product
    result=copy.deepcopy(report)
    face_lists={'sourceFaces','otherSourceFaces','hostFaces','overlapFaces','faces','ambiguousCoincidentBoundaries'}
    def remap(value,key=''):
        if key in ('hostFace','face') and isinstance(value,int): return int(ids[value])
        if key in face_lists and isinstance(value,list):
            if all(isinstance(x,int) for x in value): return [int(ids[x]) for x in value]
            return [remap(x,key) for x in value]
        if isinstance(value,dict): return {k:remap(v,k) for k,v in value.items()}
        if isinstance(value,list): return [remap(v) for v in value]
        return value
    result=remap(result)
    reduced=replace(source,**{name:getattr(source,name)[ids] for name in ('triangles','weights','face_mesh','face_first','skin','material')})
    full_surface=recover(source)
    reduced_corners=recover(reduced)['triangles'];full_corners=full_surface['triangles'][ids]
    vertex_aliases={}
    for a,b in zip(reduced_corners.ravel(),full_corners.ravel()):vertex_aliases.setdefault(int(a),set()).add(int(b))
    for zone in result['zones']:
        support=zone['support']
        support['vertices']=sorted({b for a in support['vertices'] for b in vertex_aliases[a]})
        support['edges']=[list(edge) for a,b in support.get('edges',[]) for edge in product(sorted(vertex_aliases[a]),sorted(vertex_aliases[b]))]
        support['points']=source.position[support['vertices']].tolist()
    labels=np.full(len(alias),-1,int)
    for zone in result['zones']: labels[zone['sourceFaces']]=zone['id']
    labels=labels[alias]
    for zone in result['zones']: zone['sourceFaces']=np.flatnonzero(labels==zone['id']).tolist()
    if np.any((labels<0)&full_surface['active']): raise ValueError('Physical sheet analysis did not cover every active native face')
    result['sourceFaces']=len(alias);result['activeFaces']=int(full_surface['active'].sum())
    return result,labels


def install(destination):
    import json
    from pathlib import Path
    import zone_surfaces, garment_zones
    from reference_surface import mesh_arrays
    from native_lineage import face_domains
    old_read=zone_surfaces.read_source; old_analyze=garment_zones.analyze
    def read(snapshot,*args,**kwargs):
        source=old_read(snapshot,*args,**kwargs);path=Path(snapshot);s=json.loads(path.read_text())
        native=Path(s['sourcePath'])
        if not native.is_absolute(): native=Path(kwargs.get('bundle_root') or (args[0] if args else path.parent))/native
        data=native.read_bytes();meshes=next(l for l in s['levels'] if l['id']==0)['meshes']
        source._corner_weights=np.concatenate([mesh_arrays(s,data,m,s['tables']['Bones'])[3] for m in meshes])
        source._shaped=face_domains(s,meshes)['sourceShapeFace']>=0
        return source
    def analyze(source,body,*args,**kwargs):
        reduced,ids,alias,audit=canonical_view(source,body,source._corner_weights,source._shaped)
        report,arrays=old_analyze(reduced,body,*args,**kwargs)
        report,labels=expand_report(report,ids,alias,source);report['physicalSheetAnalysis']=audit
        # Runtime consumes report only. Keep diagnostics fully native indexed too.
        lookup=np.full(len(alias),-1,int);lookup[ids]=np.arange(len(ids));lookup=lookup[alias]
        for name in ('bodyDistanceMm','area','transitionSupportWeight'): arrays[name]=arrays[name][lookup]
        arrays.update(triangles=source.triangles,sourceMesh=source.face_mesh,sourceFirstIndex=source.face_first,skin=source.skin,zone=labels)
        arrays['physicalTriangles']=zone_surfaces.recover(source)['triangles']
        destination_path=Path(destination);destination_path.mkdir(parents=True,exist_ok=True)
        (destination_path/'audit.json').write_text(json.dumps(audit,indent=2))
        np.savez_compressed(destination_path/'correspondence.npz',canonicalNativeFace=alias,analysisNativeFaces=ids)
        return report,arrays
    zone_surfaces.read_source=read;garment_zones.analyze=analyze
