"""Iterative patch averaging with detrended, mapped-normal smoothness budgets.

Reference normals specify residual magnitudes only. Every candidate is measured
again through its own shading frame; source directions never become targets.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from garment_geometry import operator
from clean_reference import normals


def frame(n):
    axis=np.eye(3)[np.argmin(abs(n))];u=np.cross(n,axis);u/=np.linalg.norm(u)
    return u,np.cross(n,u)


def residual(position,normal,patch,chart_normal):
    """Angular-vector residual after removing the patch's own broad slope trend."""
    result=np.zeros((len(position),len(patch[0])))
    for i,scales in enumerate(patch):
        for k,(ids,weight,radius) in enumerate(scales):
            nn=np.sum(chart_normal[ids]*weight[:,None],axis=0);nn/=max(np.linalg.norm(nn),1e-12);u,v=frame(nn)
            d=(position[ids]-position[i])/radius;A=np.c_[np.ones(len(ids)),d@u,d@v];w=np.sqrt(weight)
            fit=A@np.linalg.lstsq(A*w[:,None],normal[ids]*w[:,None],rcond=1e-6)[0]
            result[i,k]=np.sqrt(np.sum(weight*np.sum((normal[ids]-fit)**2,axis=1))/weight.sum())
    return result


def average(source,original,triangles,domain_face,reference_normal,mapped_normals,
            radii=(16.,28.,44.),iterations=10,broad_radius=72.,broad_limit=.25):
    p=np.asarray(source);q0=np.asarray(original);t=np.asarray(triangles);domain=np.asarray(domain_face,bool)
    if not radii or min(radii)<=0 or iterations<1 or broad_radius<=max(radii) or broad_limit<=0:raise ValueError('Invalid multiscale averaging settings')
    ids=np.unique(t[domain]);index=np.full(len(p),-1,int);index[ids]=np.arange(len(ids));tt=index[t[domain]];pp=p[ids];qq=q0[ids].copy()
    fixed_all=np.zeros(len(p),bool);fixed_all[np.unique(t[~domain])]=True
    all_edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);edge,count=np.unique(all_edges,axis=0,return_counts=True);fixed_all[np.unique(edge[count==1])]=True
    fixed=fixed_all[ids];free=np.flatnonzero(~fixed)
    edges=np.unique(np.sort(tt[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);length=np.maximum(np.linalg.norm(pp[edges[:,0]]-pp[edges[:,1]],axis=1),1e-8)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(ids),len(ids))).tocsr()
    L,mass=operator(pp,tt);patch=[];brows=[];bcols=[];bvalues=[];samples=set(range(0,len(ids),8));row=0
    for start in range(0,len(ids),64):
        batch=np.arange(start,min(start+64,len(ids)));walk=dijkstra(graph,directed=False,indices=batch,limit=broad_radius)
        for i,dist in zip(batch,walk):
            scales=[]
            for radius in radii:
                use=np.flatnonzero(dist<radius);r=dist[use]/radius;weight=(1-r)**2*mass[use];weight/=weight.sum()
                scales.append((use,weight,radius))
            patch.append(scales)
            if i in samples:
                use=np.flatnonzero(dist<broad_radius);r=dist[use]/broad_radius;weight=(1-r)**2*mass[use];weight/=weight.sum()
                brows.extend([row]*len(use));bcols.extend(use);bvalues.extend(weight);row+=1
    C=coo_matrix((bvalues,(brows,bcols)),shape=(row,len(ids))).tocsr()
    distance=dijkstra(graph,directed=False,indices=np.flatnonzero(fixed),min_only=True) if fixed.any() else np.full(len(ids),np.inf)
    u=np.clip(distance/6.,0,1);mobility=u*u*(3-2*u);mobility[fixed]=0
    reference=residual(pp,np.asarray(reference_normal)[ids],patch,normals(pp,tt))
    tolerance=np.deg2rad(.25) # magnitude tolerance, no source direction
    allowance=reference+tolerance
    def evaluate(v):
        full=q0.copy();full[ids]=v
        detail=residual(v,mapped_normals(full)[ids],patch,normals(v,tt))
        excess=np.maximum(detail-allowance,0)
        return detail,excess,float(np.mean(excess[free]**2))
    detail,excess,energy=evaluate(qq);before=detail.copy();initial_energy=energy;history=[]
    cross=lambda v:np.cross(v[tt[:,1]]-v[tt[:,0]],v[tt[:,2]]-v[tt[:,0]])
    previous_cross=cross(qq);shape_weight=mass.sum()/row*100.
    for iteration in range(iterations):
        n=normals(qq,tt);chosen=np.argmax(excess/np.maximum(allowance,tolerance),axis=1)
        gate=np.max(np.clip(excess/np.maximum(detail,1e-8),0,1),axis=1)
        height=np.zeros(len(ids))
        for i in free:
            if gate[i]<=0:continue
            use,weight,radius=patch[i][chosen[i]]
            # Fit a quadratic continuation from the surrounding trial surface.
            nn=np.sum(n[use]*weight[:,None],axis=0);nn/=max(np.linalg.norm(nn),1e-12);u,v=frame(nn)
            d=qq[use]-qq[i];x=d@u/radius;y=d@v/radius
            A=np.c_[np.ones(len(use)),x,y,x*x,x*y,y*y]
            r=np.sqrt(x*x+y*y);w=np.sqrt(weight*np.minimum(r/.25,1.)**2)
            coef=np.linalg.lstsq(A*w[:,None],(d@nn)*w,rcond=1e-5)[0]
            height[i]=coef[0]*gate[i]*mobility[i]*max(n[i]@nn,0.)
        B=[diags(n[:,k]) for k in range(3)]
        drift=qq-q0[ids];Q=diags(mass)+2.**2*L
        Q+=shape_weight*sum((C@b).T@(C@b) for b in B)
        rhs=mass*height-shape_weight*sum(b.T@(C.T@(C@drift[:,k])) for k,b in enumerate(B))
        h=np.zeros(len(ids));h[free]=spsolve(Q[free][:,free].tocsc(),rhs[free]);delta=n*h[:,None]
        accepted=False;attempts=[]
        for fraction in [1.,.5,.25,.125,.0625]:
            candidate=qq+fraction*delta;candidate[fixed]=q0[ids][fixed];cc=cross(candidate)
            if np.any(np.sum(previous_cross*cc,axis=1)<=0) or np.any(np.linalg.norm(cc,axis=1)<1e-9):
                attempts.append(dict(fraction=fraction,rejected='triangle orientation'));continue
            broadmove=np.linalg.norm(C@(candidate-q0[ids]),axis=1).max()
            if broadmove>broad_limit:
                attempts.append(dict(fraction=fraction,rejected='broad movement',broadMovementMm=float(broadmove)));continue
            newdetail,newexcess,newenergy=evaluate(candidate)
            attempts.append(dict(fraction=fraction,excessRms=float(np.sqrt(newenergy)),maximumExcess=float(newexcess[free].max()),broadMovementMm=float(broadmove)))
            if newenergy<energy*(1-1e-5) and newexcess[free].max()<=excess[free].max()+tolerance*.1:
                qq=candidate;detail=newdetail;excess=newexcess;energy=newenergy;previous_cross=cc;accepted=True;break
        history.append(dict(iteration=iteration+1,accepted=accepted,fraction=fraction if accepted else 0.,excessRms=float(np.sqrt(energy)),maximumExcess=float(excess[free].max()),attempts=attempts))
        if not accepted:break
    result=q0.copy();result[ids]=qq;move=np.linalg.norm(result-q0,axis=1);protected=np.ones(len(p),bool);protected[ids]=fixed
    data=dict(protectedVertex=protected,movementMm=move,skinVertex=ids,referenceDetail=reference,allowance=allowance,detailBefore=before,detailAfter=detail,excessAfter=excess,mobility=mobility)
    report=dict(radiiMm=list(radii),broadRadiusMm=broad_radius,broadMovementLimitMm=broad_limit,history=history,
                maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[ids[free]],95)),fixedMaximumMovementMm=float(move[protected].max()),
                broadPatchAverageMovementMaximumMm=float(np.linalg.norm(C@(qq-q0[ids]),axis=1).max()),
                excessRmsBefore=float(np.sqrt(initial_energy)),excessRmsAfter=float(np.sqrt(energy)),
                remainingExcessVertices=int(np.any(excess[free]>tolerance,axis=1).sum()),freeVertices=len(free),
                note='Detrended source and final mapped-normal residuals at multiple scales supply scalar budgets only. Iterative own-surface quadratic averaging; broad patch centres referenced to immutable original refit. Budget is not guaranteed reachable; residual excess and termination recorded.')
    return result,data,report
