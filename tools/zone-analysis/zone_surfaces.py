"""Native surface recovery for zone inference; no legacy behaviour labels.

Coordinates are millimetres. UV/material splits are observations, not zone cuts.
Coincident boundaries are joined only with a unique, oppositely traversed edge
and compatible orientation. Proximity alone never welds physical sheets.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from reference_surface import field,mesh_arrays


@dataclass
class Source:
    position: np.ndarray
    triangles: np.ndarray
    weights: np.ndarray
    face_mesh: np.ndarray
    face_first: np.ndarray
    skin: np.ndarray
    material: np.ndarray
    bone_names: list
    source_hash: str = ''
    snapshot_hash: str = ''
    material_metadata_hash: str = ''


def read_source(snapshot,bundle_root=None):
    path=Path(snapshot);raw=path.read_bytes();s=json.loads(raw)
    if s.get('schema')!=1 or s.get('modelToMm')!=1000:raise ValueError('Expected native schema-1 snapshot in model units')
    source=Path(s['sourcePath'])
    if not source.is_absolute():source=Path(bundle_root or path.parent)/source
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=s['sha256']:raise ValueError('Source hash does not match snapshot')
    metadata_path=path.parent/'materials/materials.json';metadata=metadata_path.read_bytes() if metadata_path.exists() else b''
    shaders={Path(m['path']).name.lower():m.get('material',{}).get('ShaderPackage',{}).get('Name','') for m in json.loads(metadata or b'[]')}
    bones=s['tables']['Bones'];positions=[];triangles=[];weights=[];mesh_ids=[];first=[];skin=[];materials=[];offset=0
    for mesh in next(l for l in s['levels'] if l['id']==0)['meshes']:
        v=field(data,mesh,0)[:,:3]*1000
        ix=np.frombuffer(data,'<u2',mesh['indexCount'],mesh['indexOffset']).reshape(-1,3).astype(int)
        if np.max(ix,initial=0)>=len(v):raise ValueError('Native triangle index outside vertex buffer')
        _,_,_,w=mesh_arrays(s,data,mesh,bones)
        positions.append(v);triangles.append(ix+offset);weights.append(w.mean(1));offset+=len(v)
        mesh_ids.extend([mesh['id']]*len(ix));first.extend(np.arange(len(ix))*3)
        # This is a native material identity, not a learned behavioural class.
        name=mesh['material'].lower();shader=shaders.get(name.lstrip('/'),'');is_skin=shader=='skin.shpk' if shader else ('b0001' in name or '_bibo' in name)
        skin.extend([is_skin]*len(ix));materials.extend([name]*len(ix))
    result=Source(np.concatenate(positions),np.concatenate(triangles),np.concatenate(weights),np.asarray(mesh_ids),np.asarray(first),np.asarray(skin),np.asarray(materials),bones,s['sha256'],hashlib.sha256(raw).hexdigest(),hashlib.sha256(metadata).hexdigest() if metadata else '')
    if not np.isfinite(result.position).all() or not np.isfinite(result.weights).all():raise ValueError('Nonfinite source geometry or weights')
    return result


def components(count,pairs,selected=None):
    if selected is None:selected=np.ones(count,bool)
    pairs=np.asarray(pairs,int).reshape(-1,2)
    if len(pairs):pairs=pairs[selected[pairs].all(1)]
    graph=coo_matrix((np.ones(2*len(pairs)),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(count,count)).tocsr()
    _,labels=connected_components(graph,directed=False)
    return [ids for label in np.unique(labels[selected]) if len(ids:=np.flatnonzero(selected&(labels==label)))]


def recover(source,tolerance_mm=1e-4):
    p,t=source.position,source.triangles
    if tolerance_mm<=0:raise ValueError('Surface tolerance must be positive')
    geometry=p[t];cross=np.cross(geometry[:,1]-geometry[:,0],geometry[:,2]-geometry[:,0]);double=np.linalg.norm(cross,axis=1);normal=cross/np.maximum(double[:,None],1e-15)
    active=double>1e-10
    parent=np.arange(len(p))
    def root(v):
        while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
        return int(v)
    def join(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    native={}
    for f in np.flatnonzero(active):
        for a,b in zip(t[f],np.roll(t[f],-1)):native.setdefault(tuple(sorted((int(a),int(b)))),[]).append(int(f))
    quantized=np.rint((p-p.min(0))/tolerance_mm).astype(np.int64)
    def key(v):return tuple(map(int,quantized[v]))
    boundary={}
    for edge,hits in native.items():
        if len(hits)!=1:continue
        f=hits[0];row=t[f];k=next(i for i in range(3) if {int(row[i]),int(row[(i+1)%3])}==set(edge));a,b=map(int,(row[k],row[(k+1)%3]))
        ka,kb=key(a),key(b);boundary.setdefault(tuple(sorted((ka,kb))),[]).append((f,a,b,ka,kb))
    seams=[];attachments=[];ambiguous=[]
    for group in boundary.values():
        remaining=set(range(len(group)))
        while len(remaining)>1:
            choices={}
            for i in sorted(remaining):
                f,a,b,ka,kb=group[i];possible=[]
                for j in sorted(remaining-{i}):
                    g,c,d,kc,kd=group[j]
                    if ka!=kd or kb!=kc or normal[f]@normal[g]<-.25:continue
                    if max(np.linalg.norm(p[a]-p[d]),np.linalg.norm(p[b]-p[c]))>2*tolerance_mm:continue
                    score=float(normal[f]@normal[g]-.25*np.abs(source.weights[f]-source.weights[g]).sum())
                    possible.append((score,j))
                possible.sort(reverse=True)
                if possible and (len(possible)==1 or possible[0][0]-possible[1][0]>.05):choices[i]=possible[0][1]
            matches=[(i,j) for i,j in sorted(choices.items()) if i<j and choices.get(j)==i]
            if not matches:break
            for i,j in matches:
                (f,a,b,ka,kb),(g,c,d,kc,kd)=group[i],group[j];remaining-={i,j}
                edge=dict(faces=[f,g],vertices=[[a,b],[d,c]],points=[p[a].tolist(),p[b].tolist()],lengthMm=float(np.linalg.norm(p[a]-p[b])))
                same_sheet=source.face_mesh[f]==source.face_mesh[g] and source.skin[f]==source.skin[g]
                if same_sheet:
                    join(a,d);join(b,c);seams.append(edge)
                else:
                    edge.update(kind='coincident-boundary',confidence=.9,evidence=['mutually unique matching edge','opposite boundary traversal','compatible geometric orientation'],useAsHardAttachment=False)
                    attachments.append(edge)
        if len(remaining)>2:ambiguous.append([group[i][0] for i in sorted(remaining)])
    welded=np.array([root(i) for i in range(len(p))]);physical=welded[t]
    incidence={}
    for f in np.flatnonzero(active):
        for a,b in zip(physical[f],np.roll(physical[f],-1)):incidence.setdefault(tuple(sorted((int(a),int(b)))),[]).append(int(f))
    pairs=[];edges=[];free=[];nonmanifold=[]
    for edge,hits in incidence.items():
        if len(hits)==2 and source.skin[hits[0]]==source.skin[hits[1]]:
            pairs.append(hits);edges.append(edge)
        elif len(hits)==1:free.append(dict(face=hits[0],vertices=list(edge)))
        elif len(hits)>2:nonmanifold.append(dict(vertices=list(edge),faces=hits))
        elif len(hits)==2:
            attachments.append(dict(faces=hits,vertices=[list(edge),list(edge)],points=p[list(edge)].tolist(),lengthMm=float(np.linalg.norm(p[edge[0]]-p[edge[1]])),kind='native-shared-boundary',confidence=1.,evidence=['shared native edge'],useAsHardAttachment=False))
    pairs=np.asarray(pairs,int).reshape(-1,2);edges=np.asarray(edges,int).reshape(-1,2)
    sheets=components(len(t),pairs,active)
    return dict(triangles=physical,pairs=pairs,edges=edges,free=free,seams=seams,attachments=attachments,sheets=sheets,normal=normal,area=double/2,active=active,nonmanifold=nonmanifold,ambiguous=ambiguous)
