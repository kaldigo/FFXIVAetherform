"""Project impending layer contacts before committing the drape proposal."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.linalg import factorized
from v4_local_contact import normal,tri_frame
from v4_ring_contact import strict_crossing

def nearby(p,t,z):
    g=p[t]
    mid=g.mean(1)
    radius=np.linalg.norm(g-mid[:,None],axis=2).max(1)
    lo,hi=g.min(1),g.max(1)
    tree=cKDTree(mid)
    # Include adjacent zones and same-zone near misses.
    for i in range(0,len(t),1500):
        q=tree.query_ball_point(mid[i:i+1500],radius[i:i+1500]+radius.max()+.25)
        a=np.repeat(np.arange(i,i+len(q)),[len(x) for x in q])
        b=np.concatenate(q).astype(int)
        k=(a<b)
        a,b=a[k],b[k]
        k=((lo[a]<=hi[b]+.25)&(lo[b]<=hi[a]+.25)).all(1)
        if k.any():yield a[k],b[k]

def axes(A,B):
    ea=np.roll(A,-1,axis=1)-A
    eb=np.roll(B,-1,axis=1)-B
    x=np.concatenate([normal(A)[:,None],normal(B)[:,None],
        np.cross(ea[:,:,None],eb[:,None]).reshape(-1,9,3)],axis=1)
    x/=np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1e-12)
    return np.concatenate([x,-x],axis=1)

def gaps(A,B,x):
    return (A@x.transpose(0,2,1)).min(1)-(B@x.transpose(0,2,1)).max(1)

def guard(mesh,p,z,report,keys,skin):
    t=mesh['triangles']
    ref=mesh['position'][t]
    g=p[t]
    tid=keys[t]
    blocks=[]
    for a,b in nearby(p,t,z):
        good=~(tid[a,:,None]==tid[b,None,:]).any((1,2))&~skin[a]&~skin[b]
        a,b=a[good],b[good]
        if not len(a):continue
        x=axes(g[a],g[b])
        d=gaps(g[a],g[b],x)
        d[np.linalg.norm(x,axis=2)<.99]=-np.inf
        near=d.max(1)<.24
        a,b,x,d=a[near],b[near],x[near],d[near]
        if not len(a):continue
        src=axes(ref[a],ref[b])
        gap=gaps(ref[a],ref[b],src)
        rows=np.arange(len(a))
        v=src[rows,gap.argmax(1)]
        rot=lambda i:tri_frame(g[i])@tri_frame(ref[i]).transpose(0,2,1)
        n=np.einsum('nij,nj->ni',rot(a)+rot(b),v)
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
        for group in report['shared_groups']:
            for left,right,s in [('host_zones','follower_zones',1),('follower_zones','host_zones',-1)]:
                k=np.isin(z[a],group[left])&np.isin(z[b],group[right])
                n[k]=s*normal(g[(a if s==1 else b)[k]])
        allowed=np.einsum('nki,ni->nk',x,n)>.2
        best=np.where(allowed,d,-np.inf).argmax(1)
        depth=d[rows,best]
        separated=d.max(1)>=-1e-8
        best[separated]=d[separated].argmax(1)
        target=np.where(separated,np.minimum(d.max(1)*.75,.02),.012)
        use=separated|((depth>-.65)&(d.max(1)-depth<.15)&allowed.any(1)&~strict_crossing(ref[a],ref[b]))
        if use.any():blocks.append((a[use],b[use],x[rows,best][use],target[use]))
    if not blocks:return p
    a,b,n,target=[np.concatenate(y) for y in zip(*blocks)]
    depth=(g[a]@n[:,:,None]).min(1).ravel()-(g[b]@n[:,:,None]).max(1).ravel()
    at_risk=depth<0
    free0=np.unique(tid[np.r_[a[at_risk],b[at_risk]]])
    free0=np.unique(tid[np.isin(tid,free0).any(1)])
    relevant=np.isin(tid[a],free0).any(1)|np.isin(tid[b],free0).any(1)
    a,b,n,target=a[relevant],b[relevant],n[relevant],target[relevant]
    print('Predicted close pairs',len(a),flush=True)
    ia=np.repeat(t[a],3,axis=1).ravel()
    ib=np.tile(t[b],(1,3)).ravel()
    n=np.repeat(n,9,axis=0)
    goal=np.repeat(target,9)-np.einsum('ni,ni->n',p[ia]-p[ib],n)
    valid=goal>-.9
    ia,ib,n,goal=ia[valid],ib[valid],n[valid],goal[valid]
    free=np.setdiff1d(free0,tid[skin].ravel())
    if not len(free):return p
    I=sparse.eye(keys.max()+1,format='csr')
    M=(I[keys[ia]]-I[keys[ib]])[:,free]
    edges=np.unique(np.sort(tid[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    D=(I[edges[:,0]]-I[edges[:,1]])[:,free]
    rho=10.
    solve=factorized((.6*(D.T@D)+(1+rho)*sparse.eye(len(free))+rho*(M.T@M)).tocsc())
    dual=np.zeros_like(n)
    bounded=np.zeros((len(free),3))
    limit=bounded.copy()
    proj=goal.clip(min=0)[:,None]*n
    for _ in range(90):
        u=solve(rho*(M.T@(proj-dual)+bounded-limit))
        v=M@u
        proj=v+dual
        proj+=np.maximum(goal-np.einsum('ij,ij->i',proj,n),0.)[:,None]*n
        dual+=v-proj
        bounded=u+limit
        bounded*=np.minimum(.22/np.maximum(np.linalg.norm(bounded,axis=1),1e-12),1.)[:,None]
        limit+=u-bounded
    shift=np.zeros((I.shape[0],3))
    shift[free]=bounded
    old_hits=strict_crossing(g[a],g[b])
    for _ in range(12):
        updated=p+shift[keys]
        new=strict_crossing(updated[t[a]],updated[t[b]])&~old_hits
        if not new.any():return updated
        shift[tid[np.r_[a[new],b[new]]]]=0
    return p
