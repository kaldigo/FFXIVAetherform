"""Vector clearance repair when a scalar normal-height correction folds faces."""
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye,vstack
from scipy.sparse.linalg import factorized
from garment_geometry import operator
from reference_surface import unit


def quadratic(Q,C,b,tolerance,maximum_iterations):
    rho=2.;ctc=C.T@C;solve=factorized((Q+rho*ctc).tocsc())
    x=np.zeros(Q.shape[0]);z=np.maximum(np.zeros(len(b)),b);u=np.zeros(len(b))
    for iteration in range(1,maximum_iterations+1):
        x=solve(rho*(C.T@(z-u)));ax=C@x;old=z;z=np.maximum(ax+u,b);u+=ax-z
        primal=float(np.max(abs(ax-z)));dual=float(np.max(abs(rho*(C.T@(z-old)))))
        if iteration%100==0:print('vector layers',iteration,'primal',primal,'dual',dual,flush=True)
        if primal<tolerance and dual<tolerance:return x,iteration,primal,dual
        if iteration%50==0:
            new=rho*2 if primal>5*dual else rho/2 if dual>5*primal else rho;new=np.clip(new,1/1024,1024)
            if new!=rho:u*=rho/new;rho=new;solve=factorized((Q+rho*ctc).tocsc())
    raise ValueError('Vector clearance did not converge: '+str((primal,dual)))


def constrain(flat,t,candidate,skin,fixed,w,smoothing_mm=3.,cloth_fidelity=8.,tolerance=1e-4,maximum_iterations=6000,directions=None,repair_vertices=None,**unused):
    from reconstruction_layers import gaps
    count=len(candidate);free=np.repeat(~fixed,3);m=len(w['normal'])
    if directions is None:
        B=eye(3*count,format='csr')[:,free]
    else:
        ids=np.flatnonzero(~fixed);repair=np.intersect1d(ids,repair_vertices);d=unit(directions)
        axis=np.eye(3)[np.argmin(abs(d[repair]),axis=1)];u=unit(np.cross(d[repair],axis));v=np.cross(d[repair],u)
        vertices=np.r_[ids,repair,repair];values=np.r_[d[ids],u,v];cols=np.repeat(np.arange(len(vertices)),3);rows=(vertices[:,None]*3+np.arange(3)).ravel()
        B=coo_matrix((values.ravel(),(rows,cols)),shape=(3*count,len(vertices))).tocsr()
    vertex=np.c_[t[w['clothFace']],t[w['skinFace']]];bary=np.c_[w['clothBary'],-w['skinBary']]
    values=bary[:,:,None]*w['normal'][:,None,:];columns=vertex[:,:,None]*3+np.arange(3)
    C=coo_matrix((values.ravel(),(np.repeat(np.arange(m),18),columns.ravel())),shape=(m,3*count)).tocsr()@B
    deficit=w['sourceGapMm']-gaps(candidate,t,w);authority=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel());used=authority>1e-12
    if np.any(~used&(deficit>tolerance)):raise ValueError('Vector source clearance conflicts with fixed controls')
    C=diags(1/authority[used])@C[used];b=deficit[used]/authority[used]
    L,mass=operator(flat,t);sv=np.zeros(count,bool);sv[np.unique(t[skin])]=True
    Q=B.T@kron(diags(mass*np.where(sv,1.,cloth_fidelity))+smoothing_mm**2*L,eye(3),format='csc')@B
    Q=Q.tocsc()
    Q=Q/max(float(np.median(Q.diagonal())),1e-6)
    crosses=lambda p:np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    initial=crosses(candidate);n=unit(initial);area=np.linalg.norm(initial,axis=1);active=np.zeros(len(t),bool);delta=np.zeros_like(candidate);iterations=0
    for step in range(12):
        cs=C;bounds=b
        if active.any():
            ids=np.flatnonzero(active);tv=t[ids];p=candidate+delta;e1=p[tv[:,1]]-p[tv[:,0]];e2=p[tv[:,2]]-p[tv[:,0]]
            g1=np.cross(e2,n[ids]);g2=np.cross(n[ids],e1);gradient=np.stack((-g1-g2,g1,g2),axis=1)
            columns=tv[:,:,None]*3+np.arange(3);A=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(ids)),9),columns.ravel())),shape=(len(ids),3*count)).tocsr()@B
            bound=.1*area[ids]-np.sum(np.cross(e1,e2)*n[ids],axis=1)+np.sum(gradient*delta[tv],axis=(1,2))
            scale=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());valid=scale>1e-12
            if np.any(~valid&(bound>tolerance)):raise ValueError('Vector orientation conflicts with fixed controls')
            A=diags(1/scale[valid])@A[valid];cs=vstack((C,A),format='csr');bounds=np.r_[b,bound[valid]/scale[valid]]
        x,it,primal,dual=quadratic(Q,cs,bounds,tolerance,maximum_iterations);iterations+=it;delta=(B@x).reshape(-1,3);result=candidate+delta
        ratio=np.sum(crosses(result)*n,axis=1)/np.maximum(area,1e-12);bad=ratio<.05
        if not bad.any():break
        active|=bad;print('vector orientation refinement',step+1,'faces',int(active.sum()),flush=True)
        for _ in range(30):
            delta*=.5
            if np.all(np.sum(crosses(candidate+delta)*n,axis=1)>.25*area):break
    else:raise ValueError('Vector clearance/orientation did not converge')
    remaining=w['sourceGapMm']-gaps(result,t,w)
    if remaining.max()>2*tolerance:raise ValueError('Vector clearance validation failed')
    return result,w,dict(method='vector-clearance-with-orientation',constraints=m,iterations=iterations,orientationPasses=step+1,orientationConstrainedFaces=int(active.sum()),minimumProjectedAreaRatio=float(ratio.min()),maximumClearanceDeficitMm=float(max(0,remaining.max())),minimumGapMm=float(gaps(result,t,w).min()),primalResidualMm=primal,dualResidual=dual)
