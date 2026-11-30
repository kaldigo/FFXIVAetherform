"""Source normal detail supplies a smoothness budget, never target directions."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from garment_geometry import operator
from clean_reference import normals


def fair(source,current,triangles,domain_face,reference_normal,detail_radius=8.,fidelity=4.,broad_radius=24.):
    p=np.asarray(source);q=np.asarray(current);t=np.asarray(triangles);domain=np.asarray(domain_face,bool)
    if min(detail_radius,fidelity,broad_radius)<=0:raise ValueError('Positive fairing lengths required')
    ids=np.unique(t[domain]);remap=np.full(len(p),-1,int);remap[ids]=np.arange(len(ids));tt=remap[t[domain]];pp=p[ids];qq=q[ids]
    fixed=np.zeros(len(p),bool);fixed[np.unique(t[~domain])]=True
    all_edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);edge,count=np.unique(all_edges,axis=0,return_counts=True)
    fixed[np.unique(edge[count==1])]=True;fixed=fixed[ids]
    L,mass=operator(pp,tt);S=(diags(mass)+detail_radius**2*L).tocsc()
    low=lambda x:spsolve(S,mass[:,None]*x)
    n=normals(qq,tt);ref=np.asarray(reference_normal)[ids]
    refdetail=ref-low(ref);detail=n-low(n)
    # Compare magnitudes only. Source normal directions are never transferred.
    refbudget=np.sqrt(np.maximum(spsolve(S,mass*np.sum(refdetail**2,axis=1)),0))
    roughness=np.sqrt(np.maximum(spsolve(S,mass*np.sum(detail**2,axis=1)),0))
    ratio=np.minimum(1.,refbudget/np.maximum(roughness,1e-8))
    curvature=(L@qq)/mass[:,None];broad=low(curvature)
    target=broad+ratio[:,None]*(curvature-broad)
    edges=np.unique(np.sort(tt[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    lengths=np.maximum(np.linalg.norm(pp[edges[:,0]]-pp[edges[:,1]],axis=1),1e-8)
    graph=coo_matrix((np.r_[lengths,lengths],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(ids),len(ids))).tocsr()
    distance=dijkstra(graph,directed=False,indices=np.flatnonzero(fixed),min_only=True) if fixed.any() else np.full(len(ids),np.inf)
    u=np.clip(distance/6.,0,1);mobility=u*u*(3-2*u);mobility[fixed]=0
    B=[diags(mobility*n[:,k]) for k in range(3)]
    # Sparse source-geodesic averages resist vector movement of broad patches.
    samples=np.arange(0,len(ids),8);rows=[];cols=[];values=[]
    for start in range(0,len(samples),64):
        batch=samples[start:start+64];walk=dijkstra(graph,directed=False,indices=batch,limit=broad_radius)
        for row,dist in zip(range(start,start+len(batch)),walk):
            use=np.flatnonzero(dist<broad_radius);r=dist[use]/broad_radius;weight=(1-r)**4*(1+4*r)*mass[use];weight/=weight.sum()
            rows.extend([row]*len(use));cols.extend(use);values.extend(weight)
    C=coo_matrix((values,(rows,cols)),shape=(len(samples),len(ids))).tocsr()
    K=L.T@diags(1/mass)@L
    Q=sum(b.T@K@b for b in B)+diags(mass/fidelity**4)
    shape_weight=mass.sum()/len(samples)/2.**4
    Q+=shape_weight*sum((C@b).T@(C@b) for b in B)
    rhs=sum(b.T@(L.T@(target[:,k]-curvature[:,k])) for k,b in enumerate(B))
    control=spsolve(Q.tocsc(),rhs);delta=mobility[:,None]*n*control[:,None];before=np.cross(qq[tt[:,1]]-qq[tt[:,0]],qq[tt[:,2]]-qq[tt[:,0]])
    fraction=1.
    while fraction>1/128:
        v=qq+fraction*delta;cross=np.cross(v[tt[:,1]]-v[tt[:,0]],v[tt[:,2]]-v[tt[:,0]])
        if np.all(np.sum(cross*before,axis=1)>0)&np.all(np.linalg.norm(cross,axis=1)>1e-9):break
        fraction*=.5
    else:fraction=0.;v=qq.copy()
    v[fixed]=qq[fixed];after_normal=normals(v,tt);afterdetail=after_normal-low(after_normal)
    afterrough=np.sqrt(np.maximum(spsolve(S,mass*np.sum(afterdetail**2,axis=1)),0))
    result=q.copy();result[ids]=v;move=np.linalg.norm(result-q,axis=1);protected=np.ones(len(p),bool);protected[ids]=fixed
    free=~fixed;stats=lambda x:dict(rms=float(np.sqrt(np.mean(x[free]**2))),p95=float(np.percentile(x[free],95)))
    report=dict(detailRadiusMm=detail_radius,fidelityMm=fidelity,broadRadiusMm=broad_radius,acceptedFraction=fraction,
                maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[ids[free]],95)),fixedMaximumMovementMm=float(move[protected].max()),
                referenceNormalDetail=stats(refbudget),normalDetailBefore=stats(roughness),normalDetailAfter=stats(afterrough),
                excessNormalDetailBefore=stats(np.maximum(roughness-refbudget,0)),excessNormalDetailAfter=stats(np.maximum(afterrough-refbudget,0)),
                broadAverageMovementMaximumMm=float(np.linalg.norm(C@(v-qq),axis=1).max()),
                note='Source normal magnitudes provide a local detail budget at matched source-geodesic scale. Average away excess final curvature, retaining broad current curvature with broad patch movement resistance. No source normal direction or body reference is used as a morph target.')
    full=lambda x:np.zeros(len(p))
    data=dict(protectedVertex=protected,movementMm=move)
    for name,x in [('referenceDetailBudget',refbudget),('detailBefore',roughness),('detailAfter',afterrough),('curvatureRetention',ratio),('mobility',mobility)]:
        data[name]=full(x);data[name][ids]=x
    return result,data,report
