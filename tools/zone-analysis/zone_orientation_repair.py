"""Untangle local cloth elements against transported source frames.

Only invalid elements and their immediate neighbourhood move; skin and UV
attachments remain exact. Final orientation and contact checks stay authoritative.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye
from supported_panel_guide import shell_operator
from zone_layer_quadratic import working_quadratic
from zone_solve import DegenerateCarrierError


def repair(p,t,q,reference,fixed):
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    area=np.linalg.norm(cross(p),axis=1);field=reference if callable(reference) else None;initial_reference=field(q) if field is not None else reference
    length=np.maximum(np.linalg.norm(initial_reference,axis=1),1e-20);n=initial_reference/length[:,None]
    minimum=.01*area;valid=area>1e-9
    score=lambda v:np.einsum('ni,ni->n',cross(v),field(v)/length[:,None] if field is not None else n)
    bad=valid&(score(q)<=minimum)
    if not bad.any():return q.copy(),dict(initialInvalidFaces=0,remainingInvalidFaces=0,maximumMovementMm=0.)
    patch=np.unique(t[bad])
    for _ in range(2):patch=np.unique(t[np.isin(t,patch).any(1)])
    free=patch[~fixed[patch]];local=np.flatnonzero(np.isin(t,free).any(1)&valid)
    if field is not None and hasattr(field,'affected_faces'):
        affected=field.affected_faces(free);local=np.union1d(local,affected[valid[affected]])
    if not len(free):return q.copy(),dict(initialInvalidFaces=int(bad.sum()),remainingInvalidFaces=int(bad.sum()),blockedByExactControls=True)
    L,mass=shell_operator(p,t);energy=diags(np.maximum(mass,1e-6))+18.**2*L
    H=kron(energy[free][:,free],eye(3),format='csc');H/=max(float(np.median(H.diagonal())),1e-6)
    index=np.full(len(p),-1,int);index[free]=np.arange(len(free));result=q.copy();history=[]
    for iteration in range(12):
        current=score(result);deficit=minimum[local]-current[local]
        if deficit.max(initial=0)<1e-6:break
        if field is not None and hasattr(field,'gradient'):
            vertices,gradient=field.gradient(result,local);gradient=gradient/length[local,None,None]
        else:
            vertices=t[local];a,b,c=result[vertices].transpose(1,0,2);normal=n[local]
            gradient=np.stack([np.cross(b-c,normal),np.cross(c-a,normal),np.cross(a-b,normal)],axis=1)
        vertex=index[vertices];active=vertex>=0
        rows=np.broadcast_to(np.arange(len(local))[:,None,None],gradient.shape)[np.repeat(active[:,:,None],3,axis=2)]
        cols=(vertex[:,:,None]*3+np.arange(3))[np.repeat(active[:,:,None],3,axis=2)]
        values=gradient[np.repeat(active[:,:,None],3,axis=2)]
        A=coo_matrix((values,(rows,cols)),shape=(len(local),3*len(free))).tocsr()
        authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());used=authority>1e-10
        delta,_,_,_=working_quadratic(H,diags(1/authority[used])@A[used],deficit[used]/authority[used],1e-6,2000)
        change=delta.reshape(-1,3);old=float(np.maximum(deficit,0).sum());scale=1.
        for _ in range(16):
            trial=result.copy();trial[free]+=scale*change
            try:improved=float(np.maximum(minimum[local]-score(trial)[local],0).sum())<old
            except DegenerateCarrierError:improved=False
            if improved:break
            scale*=.5
        else:break
        result=trial;history.append(float(np.maximum(minimum[local]-score(result)[local],0).max(initial=0)))
    remaining=valid&(score(result)<=0)
    return result,dict(initialInvalidFaces=int(bad.sum()),remainingInvalidFaces=int(remaining.sum()),maximumMovementMm=float(np.linalg.norm(result-q,axis=1).max(initial=0)),protectedErrorMm=float(np.linalg.norm(result[fixed]-q[fixed],axis=1).max(initial=0)),history=history)
