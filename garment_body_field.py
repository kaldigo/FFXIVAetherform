"""Garment-independent rigid-guided MLS on a shared body correspondence.

UV addresses select a source point; they are not absolute final-space pins
until the common field has been evaluated. Intrinsic neighbourhoods prevent
spatially close but disconnected/opposing body sheets sharing a fit. The same
body-only field drives every garment vertex; gear offsets are not filtered.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from garment_geometry import operator,body_rotations,project_rotation
from clean_reference import normals
from reference_surface import patches,evaluate,unit


def source_queries(atlas,face,bary):
    p=atlas['mappedPosition'];t=atlas['bodyTriangles']
    controls,_=patches(p[t],normals(p,t)[t],t)
    return evaluate(controls,face,bary)


def displacement(source,target,triangles,query,face,radius=15.,bary=None):
    """Rigid motion is exact; remaining strain is fitted in the source tangent.

    Thin surfaces cannot support an unconstrained normal-direction derivative.
    Existing body rotation supplies that derivative. Intrinsic support adapts
    to the local triangulation density instead of extrapolating sparse fits.
    """
    if radius<=0:raise ValueError('Body field radius must be positive')
    p=np.asarray(source);target=np.asarray(target);t=triangles;face=np.asarray(face,int)
    edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    length=np.maximum(np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1),1e-8)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(p),len(p))).tocsr()
    used=np.unique(t[face]);neighbours={};limit=max(4*radius,6*float(np.median(length)))
    for start in range(0,len(used),64):
        ids=used[start:start+64];dist=dijkstra(graph,directed=False,indices=ids,limit=limit)
        for i,row in zip(ids,dist):
            keep=np.flatnonzero(np.isfinite(row));neighbours[int(i)]=(keep,row[keep])
    if bary is None:bary=np.full((len(query),3),1/3)
    rotations=body_rotations(p,target,t);n=normals(p,t)
    axis=np.eye(3)[np.argmin(abs(n),axis=1)];u=unit(np.cross(n,axis));v=np.cross(n,u)
    delta=target-p;values=np.zeros_like(p);jacobian=np.zeros((len(p),3,3));counts=[];supports=[]
    # Fit once at each body vertex, never independently on either side of an
    # edge. A garment's query set cannot change these body-only coefficients.
    for i in used:
        candidates,walk=neighbours[int(i)];distance=np.linalg.norm(p[candidates]-p[i],axis=1)
        distance=np.where(walk<=2*np.maximum(radius,distance),distance,np.inf)
        kth=np.partition(distance,min(11,len(distance)-1))[min(11,len(distance)-1)]
        support=max(radius,float(kth)*1.15,1e-6);keep=distance<support
        candidates_i=candidates[keep];relative=p[candidates_i]-p[i];r=distance[keep]/support
        weight=(1-r)**4*(4*r+1);A=np.c_[np.ones(len(relative)),relative@u[i]/support,relative@v[i]/support];w=np.sqrt(weight)
        rigid=rotations[i]-np.eye(3);residual=delta[candidates_i]-relative@rigid.T
        coefficients=np.linalg.lstsq(A*w[:,None],residual*w[:,None],rcond=1e-5)[0]
        values[i]=coefficients[0]
        jacobian[i]=rigid+np.outer(coefficients[1]/support,u[i])+np.outer(coefficients[2]/support,v[i])
        counts.append(len(relative));supports.append(support)
    source_controls,_=patches(p[t],n[t],t);controls={}
    for exponent,control in source_controls.items():
        if max(exponent)==3:
            k=int(np.argmax(exponent));controls[exponent]=values[t[:,k]]
        elif max(exponent)==2:
            k=int(np.argmax(exponent));vertex=t[:,k]
            controls[exponent]=values[vertex]+np.einsum('nij,nj->ni',jacobian[vertex],control-p[vertex])
    edge_mean=np.mean([v for e,v in controls.items() if max(e)==2],axis=0)
    controls[1,1,1]=edge_mean+(edge_mean-values[t].mean(1))/2
    out=evaluate(controls,face,bary)
    source_point=evaluate(source_controls,face,bary)
    R=project_rotation(np.einsum('ni,nijk->njk',bary,rotations[t[face]]))
    out+=np.einsum('nij,nj->ni',R-np.eye(3),query-source_point)
    return out,dict(minimumRadiusMm=radius,medianSupportRadiusMm=float(np.median(supports)),maximumSupportRadiusMm=float(max(supports)),minimumSamples=int(min(counts)),medianSamples=float(np.median(counts)),method='Body-vertex rigid-guided tangent MLS; shared cubic edge controls; intrinsic density-adaptive neighbourhoods')


def bindings(mesh,binding,atlas,radius=15.,mode='mls'):
    result={k:binding[k].copy() for k in binding.files} if hasattr(binding,'files') else {k:v.copy() for k,v in binding.items()}
    query=source_queries(atlas,result['bodyFace'],result['bodyBary'])
    if mode=='mls':
        delta,report=displacement(atlas['mappedPosition'],atlas['targetPosition'],atlas['bodyTriangles'],query,result['bodyFace'],radius,result['bodyBary'])
    elif mode=='consistent-pn':
        delta=result['targetAnchor']-query;report={}
    else:raise ValueError('Unknown body-field diagnostic mode')
    original=result['targetAnchor'].copy();anchor=result['sourceAnchor'];target=anchor+delta
    fixed=result['uvBackedVertex'].astype(bool);free=np.flatnonzero(~fixed);pins=np.flatnonzero(fixed)
    L,mass=operator(mesh['position'],mesh['triangles']);Q=diags(mass)+18**2*L;smooth=delta.copy()
    if len(free):smooth[free]=spsolve(Q[free][:,free].tocsc(),mass[free,None]*delta[free]-Q[free][:,pins]@delta[pins])
    result.update(targetAnchor=target,effectiveTargetAnchor=anchor+smooth,
                  originalTargetAnchor=original,bodyFieldSourcePosition=query,bodyFieldDisplacement=delta)
    error=np.linalg.norm(query-anchor,axis=1);movement=np.linalg.norm(target-original,axis=1)
    report.update(mode=mode,sourceSurfaceMismatchUvP95Mm=float(np.percentile(error[fixed],95)) if fixed.any() else 0.,
                  correctedTargetChangeMaximumMm=float(movement.max()),correctedUvTargetChangeP95Mm=float(np.percentile(movement[fixed],95)) if fixed.any() else 0.,
                  note='UV/source/body addresses and original offsets remain unchanged. Final UV positions lock only after the common body field is evaluated. No garment-specific masks or garment-geometry smoothing.')
    return result,report
