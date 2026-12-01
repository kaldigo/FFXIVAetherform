"""Coherent transition bands between inferred zones, not new local classifiers."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def build_transitions(source,surface,labels,zones):
    n=len(labels);centres=source.position[source.triangles].mean(1);pairs=surface['pairs'];groups={}
    field=np.array([1. if z>=0 and zones[z].get('effectiveModel',zones[z]['model'])=='supported-sheet' else 0. for z in labels])
    for i,(a,b) in enumerate(pairs):
        za,zb=int(labels[a]),int(labels[b])
        if za==zb or min(za,zb)<0:continue
        modes={zones[z].get('effectiveModel',zones[z]['model']) for z in (za,zb)}
        if 'supported-sheet' not in modes or not modes.intersection({'body-relative','articulated-shell'}):continue
        groups.setdefault(tuple(sorted((za,zb))),[]).append(i)
    records=[];blended=np.zeros(n,bool);nearest=np.full(n,np.inf)
    for key,ids in sorted(groups.items()):
        edges=surface['edges'][ids];length=np.linalg.norm(source.position[edges[:,0]]-source.position[edges[:,1]],axis=1)
        width=float(np.clip(2*np.median(length),10.,40.))
        selected=np.isin(labels,key);allowed=selected[pairs].all(1);pp=pairs[allowed];cost=np.maximum(np.linalg.norm(centres[pp[:,0]]-centres[pp[:,1]],axis=1),1e-5)
        graph=coo_matrix((np.r_[cost,cost],(np.r_[pp[:,0],pp[:,1]],np.r_[pp[:,1],pp[:,0]])),shape=(n,n)).tocsr()
        seeds=np.unique(pairs[ids]);distance=dijkstra(graph,directed=False,indices=seeds,min_only=True,limit=width)
        faces=np.flatnonzero(selected&np.isfinite(distance));side=np.array([1 if zones[labels[f]].get('effectiveModel',zones[labels[f]]['model'])=='supported-sheet' else -1 for f in faces])
        u=np.clip(.5+.5*side*distance[faces]/width,0,1);value=u*u*(3-2*u)
        # Compatible bands share the same body/support sign. Their union uses
        # nearest normalized geodesic distance, independent of iteration order.
        overlap=faces[blended[faces]];normalized=distance[faces]/width;closer=normalized<nearest[faces]
        field[faces[closer]]=value[closer];nearest[faces[closer]]=normalized[closer];blended[faces]=True
        records.append(dict(id=len(records),zones=list(key),kind='continuous-zone-transition',widthMm=width,widthEvidence='twice median interface edge length, globally bounded to 10–40 mm',sourceEdges=edges.tolist(),sourceFaces=faces.tolist(),supportWeights=value.tolist(),overlapFaces=overlap.tolist(),overlapResolution='nearest compatible interface in normalized geodesic distance',supportDegreesShared=True))
    return records,field
