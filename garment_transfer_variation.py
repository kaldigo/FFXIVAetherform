"""Conservative trial for transfer-added skin curvature; no garment masks.

Keep the saved low-frequency morph and carried source curvature. Only free
analysis-classified skin can move, along the current geometric normal. Source
detail resists correction and a geodesic taper protects pinned attachments.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from clean_reference import normals
from garment_geometry import operator,curvature_system


def trial(source,current,triangles,rotation,analysis,uv_fixed,radius=12.,
          fidelity=2.5,taper_mm=8.,maximum_movement=.25):
    if radius<=0 or fidelity<=0 or taper_mm<=0 or maximum_movement<=0:
        raise ValueError('Trial lengths must be positive')
    p=np.asarray(source);q=np.asarray(current);t=triangles
    skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True
    eligible=np.zeros(len(p),bool);eligible[np.unique(t[skin])]=True
    # Shared clothing vertices are boundaries, not free skin interior.
    eligible[np.unique(t[~skin])]=False
    fixed=np.asarray(uv_fixed,bool).copy()
    for key in ['featureVertices','reconstructionProtectedVertices']:
        fixed[np.asarray(analysis.get(key,[]),int)]=True
    fixed|=~eligible
    edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    length=np.maximum(np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1),1e-8)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(p),len(p))).tocsr()
    if fixed.any():distance=dijkstra(graph,directed=False,indices=np.flatnonzero(fixed),min_only=True)
    else:distance=np.full(len(p),np.inf)
    u=np.clip(distance/taper_mm,0,1);taper=u*u*(3-2*u)
    L,mass,expected,low,excess,_,_=curvature_system(p,t,q,rotation,radius,fidelity)
    source_curvature=(L@p)/mass[:,None]
    smooth_source=spsolve((diags(mass)+radius**2*L).tocsc(),mass[:,None]*source_curvature)
    detail=np.linalg.norm(source_curvature-smooth_source,axis=1)
    pool=detail[eligible];scale=max(float(np.percentile(pool,75)),1e-8) if len(pool) else 1.
    resistance=1/(1+(detail/scale)**4)
    mobility=taper*resistance;mobility[fixed]=0
    normal=normals(q,t);basis=mobility[:,None]*normal
    K=L.T@diags(1/mass)@L
    Q=sum(diags(basis[:,k])@K@diags(basis[:,k]) for k in range(3))+diags(mass/fidelity**4)
    rhs=-np.sum(basis*(L.T@excess),axis=1)
    free=np.flatnonzero(~fixed);h=np.zeros(len(p))
    if len(free):h[free]=spsolve(Q[free][:,free].tocsc(),rhs[free])
    proposal=basis*h[:,None]
    cap=min(1.,maximum_movement/max(float(np.linalg.norm(proposal,axis=1).max()),1e-12))
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    before=cross(q);result=q.copy();alpha=0.
    energy=lambda v:float(np.sum(mass[:,None]*((L@v-expected)/mass[:,None]-low)**2))
    original_energy=energy(q)
    for fraction in [cap,cap*.5,cap*.25,cap*.125,0.]:
        v=q+fraction*proposal;c=cross(v)
        valid=np.all(np.sum(before*c,axis=1)>0)&np.all(np.linalg.norm(c,axis=1)>1e-9)
        if valid and energy(v)<=original_energy+1e-9:result=v;alpha=fraction;break
    assert np.array_equal(result[fixed],q[fixed])
    move=np.linalg.norm(result-q,axis=1)
    report=dict(radiusMm=radius,fidelityMm=fidelity,taperMm=taper_mm,movementCapMm=maximum_movement,
                fixedVertices=int(fixed.sum()),freeSkinVertices=len(free),acceptedFraction=float(alpha),
                maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[free],95)) if len(free) else 0.,
                curvatureEnergyBefore=original_energy,curvatureEnergyAfter=energy(result),sourceDetailScalePerMm=scale,
                fixedMaximumMovementMm=float(move[fixed].max()) if fixed.any() else 0.,
                note='Separate normal-only trial. Low-frequency morph target and source curvature are retained; scale separation is not semantic feature classification. Pinned mapping targets are not changed.')
    return result,dict(protectedVertex=fixed,mobility=mobility,taper=taper,sourceDetailCurvature=detail,normal=normal,movementMm=move,displacement=result-q),report
