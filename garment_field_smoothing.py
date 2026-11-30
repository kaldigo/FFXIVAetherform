"""Filter transfer displacement on the source surface, retaining source geometry.

Analysis supplies the eligible domain and fixed interfaces. Intrinsic local
affine regression reproduces affine transfers and never averages across sheets.
This experimental filter does not construct target body/normal references.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def smooth(source,current,triangles,domain_face,fixed_vertex,radius=16.,taper=6.):
    p=np.asarray(source,float);q=np.asarray(current,float);t=np.asarray(triangles,int)
    if radius<=0 or taper<=0:raise ValueError('Positive smoothing and taper radii required')
    if p.shape!=q.shape or not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('Invalid matching positions')
    domain=np.asarray(domain_face,bool);eligible=np.zeros(len(p),bool);eligible[np.unique(t[domain])]=True
    fixed=np.asarray(fixed_vertex,bool).copy();fixed|=~eligible
    # Shared clothing/skin boundaries remain exact. Open boundaries also stay fixed.
    fixed[np.unique(t[~domain])]=True
    all_edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    unique,count=np.unique(all_edges,axis=0,return_counts=True);fixed[np.unique(unique[count==1])]=True
    edges=np.unique(np.sort(t[domain][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    length=np.maximum(np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1),1e-8)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(p),len(p))).tocsr()
    pins=np.flatnonzero(fixed&eligible)
    distance=dijkstra(graph,directed=False,indices=pins,min_only=True) if len(pins) else np.full(len(p),np.inf)
    u=np.clip(distance/taper,0,1);mobility=u*u*(3-2*u);mobility[fixed]=0
    d=q-p;filtered=d.copy();ids=np.flatnonzero(~fixed);samples=[]
    for start in range(0,len(ids),64):
        batch=ids[start:start+64];walk=dijkstra(graph,directed=False,indices=batch,limit=radius)
        for i,dist in zip(batch,walk):
            use=np.flatnonzero(dist<radius);r=dist[use]/radius
            w=np.sqrt((1-r)**4*(1+4*r));A=np.c_[np.ones(len(use)),(p[use]-p[i])/radius]
            # The intercept is the smoothed displacement at this same source point.
            # Relative displacement improves numerical accuracy under large translation.
            coefficient=np.linalg.lstsq(A*w[:,None],(d[use]-d[i])*w[:,None],rcond=1e-6)[0]
            filtered[i]=d[i]+coefficient[0];samples.append(len(use))
    proposed=mobility[:,None]*(filtered-d)
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    before=cross(q);fraction=1.
    while fraction>1/128:
        candidate=q+fraction*proposed;after=cross(candidate)
        if np.all(np.sum(before*after,axis=1)>0)&np.all(np.linalg.norm(after,axis=1)>1e-9):break
        fraction*=.5
    else:fraction=0.;candidate=q.copy()
    candidate[fixed]=q[fixed];move=np.linalg.norm(candidate-q,axis=1)
    report=dict(radiusMm=radius,taperMm=taper,acceptedFraction=fraction,freeVertices=len(ids),
                maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[ids],95)) if len(ids) else 0.,
                fixedMaximumMovementMm=float(move[fixed].max()) if fixed.any() else 0.,
                medianNeighbourSamples=float(np.median(samples)) if samples else 0.,
                note='One source-geodesic local affine filter of transfer displacement. Source geometry is added back unchanged. Clothing, open edges and analysis interfaces are fixed; interior target positions can move. No body-normal or height reference.')
    return candidate,dict(protectedVertex=fixed,mobility=mobility,originalDisplacement=d,filteredDisplacement=filtered,movementMm=move),report
