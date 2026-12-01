"""Pose-space weight fitting. Input geometry and garment-owned channels are immutable.

Targets describe body-relative garment movement, not a replacement body surface.
This module has no garment identifiers, anatomical masks or PHYB binary editing.
"""
import numpy as np
from scipy.sparse import coo_matrix


def pack_authored(weights,capacity,native=None):
    """Make interpolated samples GPU-representable before locking owned lanes.

    Native byte weights are retained exactly. Newly sampled vertices may have
    more influences than the shader permits; use the same stable largest-mass
    reduction and total-255 quantization required by a native vertex writer.
    """
    w=np.asarray(weights,float);capacity=np.asarray(capacity,int)
    if w.ndim!=2 or capacity.shape!=(len(w),) or not np.isfinite(w).all() or w.min()<-1e-10:raise ValueError('Invalid authored weights')
    if np.any((capacity<1)|(capacity>8)):raise ValueError('Invalid shader influence capacity')
    np.testing.assert_allclose(w.sum(1),1,atol=1e-9)
    native=np.zeros(len(w),bool) if native is None else np.asarray(native,bool)
    out=np.zeros_like(w);lost=[]
    for i,row in enumerate(w):
        ids=np.flatnonzero(row>1e-12);ids=ids[np.argsort(-row[ids],kind='stable')]
        if native[i] and (len(ids)>capacity[i] or np.max(abs(row*255-np.rint(row*255)))>1e-7):raise ValueError('Native authored weights are not exactly byte-representable')
        selected=ids[:capacity[i]];mass=row[selected].sum()
        if mass<=0:raise ValueError('Empty authored weight row')
        raw=np.maximum(row[selected],0)/mass*255;integer=np.floor(raw).astype(int)
        order=np.argsort(-(raw-integer),kind='stable');integer[order[:255-integer.sum()]]+=1
        out[i,selected]=integer/255;lost.append(max(0.,1.-mass))
        if native[i]:np.testing.assert_allclose(out[i],row,rtol=0,atol=1e-10)
    return out,dict(nativeRows=int(native.sum()),interpolatedRows=int((~native).sum()),maximumDiscardedInfluenceMass=float(max(lost,default=0)),maximumWeightL1Change=float(np.max(abs(out-w).sum(1),initial=0)),nativeWeightsPreserved=True)


def simplex(values, mass, allowed):
    """Euclidean projection onto each row's nonnegative, masked mass simplex."""
    z=np.where(allowed,values,-1e20)
    u=np.sort(z,axis=1)[:,::-1];s=np.cumsum(u,axis=1)-mass[:,None]
    k=np.arange(1,z.shape[1]+1);valid=u-s/k>0
    rho=np.maximum(valid.sum(1),1)-1
    cut=s[np.arange(len(z)),rho]/(rho+1)
    return np.where(allowed,np.maximum(z-cut[:,None],0),0)


def polar(matrix):
    u,_,v=np.linalg.svd(matrix)
    sign=np.linalg.det(u@v);u=u.copy();u[:,:,-1]*=sign[:,None]
    return u@v


def relative_target(position, old_position, new_position, source_position,
                    posed_source, posed_old, posed_new, old_linear, new_linear,
                    static_rotation):
    """Carry original garment/body relative motion into the AF attachment frame.

    Original triangles must be posed before their barycentric points are sampled.
    Polar factors transport frames without introducing blended-matrix scale.
    Common rigid motion cancels exactly, including nonzero garment offsets.
    """
    ro=polar(old_linear);rn=polar(new_linear)
    residual=posed_source-posed_old-np.einsum('nij,nj->ni',ro,source_position-old_position)
    local=np.einsum('nji,nj->ni',ro,residual)
    transported=np.einsum('nij,nj->ni',static_rotation,local)
    return posed_new+np.einsum('nij,nj->ni',rn,position-new_position+transported)


def pack(weights, owned, capacity):
    """Shader capacity and byte packing; lock the rounded authored own-bone mass."""
    w=np.asarray(weights);locked=np.rint(w[:,owned]*255).astype(int)
    if (np.count_nonzero(locked,axis=1)>capacity).any():
        raise ValueError('Garment-owned channels exceed shader capacity')
    out=np.zeros_like(w);out[:,owned]=locked/255
    free=np.flatnonzero(~owned)
    for i in range(len(w)):
        budget=255-int(locked[i].sum());slots=int(capacity[i])-np.count_nonzero(locked[i])
        if budget<0:raise ValueError('Garment-owned channels exceed byte mass')
        if budget==0:continue
        if slots<=0:raise ValueError('No output slots remain for body mass')
        order=free[np.argsort(-w[i,free],kind='stable')[:slots]]
        if w[i,order].sum()<=0:raise ValueError('Empty free body mass')
        scaled=w[i,order]/w[i,order].sum()*budget;p=np.floor(scaled).astype(int)
        idx=np.argsort(-(scaled-p),kind='stable')[:budget-p.sum()];p[idx]+=1
        out[i,order]=p/255
    return out


def fit(features, target, authored, owned, capacity, edges, frozen,
        coupling=4., prior=0.25, iterations=600,eligible=None):
    """Fit pose displacements with continuity of weight corrections along the mesh.

    Rows sharing an authored seam must be collapsed by the caller. The objective
    is in mm squared. Coupling/prior are provisional trial parameters, not an
    acceptance guarantee. A second fit accounts for actual output influence slots.
    """
    k,n,b,_=features.shape
    assert target.shape==(k,n,3) and authored.shape==(n,b)
    assert np.isfinite(features).all() and np.isfinite(target).all()
    np.testing.assert_allclose(authored.sum(1),1,atol=1e-9)
    mass=1-authored[:,owned].sum(1)
    if (mass<-1e-10).any():raise ValueError('Invalid authored own-bone mass')
    mass=np.maximum(mass,0.)
    allowed=(np.abs(features).max((0,3))>1e-10)|(authored>0)
    if eligible is not None:allowed&=np.asarray(eligible,bool)
    allowed[:,owned]=False
    # The data Hessian has no inter-vertex blocks; a common safe step is enough.
    gram=np.einsum('knbi,knci->nbc',features,features)/k
    rhs=np.einsum('knbi,kni->nb',features,target)/k
    rows=np.r_[edges[:,0],edges[:,1]];cols=np.r_[edges[:,1],edges[:,0]]
    graph=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()
    degree=np.asarray(graph.sum(1)).ravel()
    # Symmetric normalized Laplacian bounds the coupling eigenvalue by two.
    inv=np.where(degree>0,1/np.sqrt(np.maximum(degree,1)),0)
    def lap(x):return (degree>0)[:,None]*x-inv[:,None]*(graph@(inv[:,None]*x))
    step=1/(np.linalg.eigvalsh(gram).max()+2*coupling+prior+1e-9)
    fixed=authored.copy();w=authored.copy();history=[]
    for phase in range(2):
        if phase:
            slots=capacity-np.count_nonzero(authored[:,owned],axis=1)
            active=np.zeros_like(allowed)
            for i in range(n):
                ids=np.flatnonzero(allowed[i]);ids=ids[np.argsort(-w[i,ids],kind='stable')[:slots[i]]];active[i,ids]=True
            allowed=active
        y=w.copy();momentum=1.
        for it in range(iterations):
            delta=y-authored
            gradient=np.einsum('nbc,nc->nb',gram,y)-rhs+prior*delta+coupling*lap(delta)
            trial=y-step*gradient
            next_=simplex(trial,mass,allowed);next_[:,owned]=fixed[:,owned];next_[frozen]=fixed[frozen]
            error=float(np.max(abs(next_-w)))
            m=(1+np.sqrt(1+4*momentum*momentum))/2
            y=next_+((momentum-1)/m)*(next_-w);w=next_;momentum=m
            if it>25 and error<1e-8:break
        history.append(dict(phase=phase,iterations=it+1,maximumLastWeightChange=error))
    result=pack(w,owned,capacity)
    # Frozen regions retain the packed authored data, rather than being rebound.
    result[frozen]=pack(authored[frozen],owned,capacity[frozen])
    return result,dict(history=history,couplingMm2=coupling,priorMm2=prior,
                       maximumWeightSumError=float(abs(result.sum(1)-1).max()),
                       maximumInfluences=int(np.count_nonzero(result,axis=1).max()))


def orientation_guard(position,triangles,features,bone_linear,weights,owned,
                      capacity,frozen,minimum_area_ratio=.1,sweeps=100):
    """Local nonlinear inequality projection, with exact seam/own-bone protection.

    Constrains carried orientation at supplied pose samples, not self-collision.
    Every sweep evaluates byte-packed weights too. Unresolved constraints are
    returned explicitly; a candidate must not be accepted on solver error alone.
    """
    p=np.asarray(position);t=triangles;w=weights.copy();before=w.copy()
    raw=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    area=np.linalg.norm(raw,axis=1);rest=raw/np.maximum(area[:,None],1e-15)
    allowed=w>0;allowed[:,owned]=False;mass=1-w[:,owned].sum(1)
    history=[]
    for sweep in range(sweeps):
        count=0;worst=1.
        for k in range(len(features)):
            feature=features[k];q=p+np.einsum('nbi,nb->ni',feature,w)
            blend=np.einsum('nb,bij->nij',w,bone_linear[k]);mean=blend[t].mean(1)
            normal=np.linalg.solve(mean.transpose(0,2,1),rest[...,None])[...,0]
            normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-15)
            dot=np.einsum('fi,fi->f',np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]),normal)
            bad=np.flatnonzero((dot<minimum_area_ratio*area)&(area>1e-9));bad=bad[np.argsort(dot[bad]/area[bad])]
            count+=len(bad);worst=min(worst,float(np.min(dot/np.maximum(area,1e-15))))
            for face in bad:
                ids=t[face];points=q[ids];n=normal[face]
                value=np.dot(np.cross(points[1]-points[0],points[2]-points[0]),n)
                deficit=minimum_area_ratio*area[face]-value
                if deficit<=0:continue
                gp=np.array([np.cross(points[1]-points[2],n),np.cross(points[2]-points[0],n),np.cross(points[0]-points[1],n)])
                grad=np.einsum('vbi,vi->vb',feature[ids],gp)
                mask=allowed[ids]&~frozen[ids,None]
                # Project the constraint gradient into each row's mass tangent.
                grad=np.where(mask,grad,0);grad-=mask*(grad.sum(1)/np.maximum(mask.sum(1),1))[:,None]
                den=np.sum(grad*grad)
                if den<1e-18:continue
                trial=w[ids]+1.1*deficit/den*grad
                next_=simplex(trial,mass[ids],allowed[ids]);next_[:,owned]=before[ids][:,owned];next_[frozen[ids]]=before[ids][frozen[ids]]
                w[ids]=next_;q[ids]=p[ids]+np.einsum('vbi,vb->vi',feature[ids],next_)
        packed=pack(w,owned,capacity);remaining=0;minimum=1.
        for k in range(len(features)):
            q=p+np.einsum('nbi,nb->ni',features[k],packed)
            blend=np.einsum('nb,bij->nij',packed,bone_linear[k]);mean=blend[t].mean(1)
            normal=np.linalg.solve(mean.transpose(0,2,1),rest[...,None])[...,0];normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-15)
            ratio=np.einsum('fi,fi->f',np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]),normal)/np.maximum(area,1e-15)
            remaining+=int(np.sum((ratio<=0)&(area>1e-9)));minimum=min(minimum,float(np.min(ratio[area>1e-9])))
        history.append(dict(sweep=sweep+1,violatedSoftMargins=count,packedReversals=remaining,packedMinimumAreaRatio=minimum))
        if count==0 and remaining==0:break
    packed,integer_report=integer_orientation_guard(p,t,features,bone_linear,packed,owned,capacity,frozen,minimum_area_ratio)
    return packed,dict(history=history,integerRefinement=integer_report,minimumRequestedAreaRatio=minimum_area_ratio,
                       maximumWeightCorrection=float(np.max(abs(packed-before))),
                       packedTrainingReversalsBeforeIntegerRefinement=remaining)


def integer_orientation_guard(p,t,features,bone_linear,weights,owned,capacity,frozen,margin,passes=30):
    """Search valid one-byte exchanges: rounding must be inside the constraint solve."""
    w=weights.copy();q=p[None]+np.einsum('knbi,nb->kni',features,w)
    raw=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);area=np.linalg.norm(raw,axis=1);rest=raw/np.maximum(area[:,None],1e-15)
    incident=[[] for _ in p]
    for f,tri in enumerate(t):
        for v in tri:incident[v].append(f)
    history=[]
    for iteration in range(passes):
        norm=[]
        for matrices in bone_linear:
            blend=np.einsum('nb,bij->nij',w,matrices);a=blend[t].mean(1)
            n=np.linalg.solve(a.transpose(0,2,1),rest[...,None])[...,0];norm.append(n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-15))
        norm=np.array(norm)
        def ratios(points,faces):
            return np.einsum('kfi,kfi->kf',np.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0]),norm[:,faces])/np.maximum(area[faces],1e-15)
        ratio=ratios(q[:,t],np.arange(len(t)));bad=np.any(ratio<margin,axis=0);vertices=np.unique(t[bad]);vertices=vertices[~frozen[vertices]];changes=0
        for v in vertices:
            faces=np.array(incident[v]);points=q[:,t[faces]].copy();r=ratios(points,faces);score=float(np.sum(np.maximum(margin-r,0)**2));best=None
            if score<1e-14:continue
            donors=np.flatnonzero((w[v]>0)&~owned)
            for a in donors:
                for b in np.flatnonzero((weights[v]>0)&~owned):
                    if a==b:continue
                    if w[v,b]==0 and w[v,a]>1/255+1e-12 and np.count_nonzero(w[v])>=capacity[v]:continue
                    delta=(features[:,v,b]-features[:,v,a])/255
                    candidate=points+delta[:,None,None,:]*(t[faces]==v)[None,:,:,None]
                    rr=ratios(candidate,faces);s=float(np.sum(np.maximum(margin-rr,0)**2))
                    if s<score-1e-12:score=s;best=(a,b,delta)
            if best:
                a,b,delta=best;w[v,a]=max(0,w[v,a]-1/255);w[v,b]+=1/255;q[:,v]+=delta;changes+=1
        history.append(dict(passNumber=iteration+1,byteExchanges=changes))
        if changes==0:break
    return w,dict(history=history)
