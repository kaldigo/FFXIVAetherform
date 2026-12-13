"""Blend ring guidance with the registered saddle between independent legs."""
import numpy as np
from scipy.spatial import cKDTree

def pelvis(rest,broad,source,target):
    start=source.reshape(-1,3)
    finish=target.reshape(-1,3)
    p,idx=np.unique(start,axis=0,return_index=True)
    delta=finish[idx]-p
    scale=p[:,1].max()/1446.
    y0=p[(abs(p[:,0])<6*scale)&(p[:,1]>500*scale),1].min()
    y=(rest[:,1]-y0)/scale
    weight=np.clip((y+145)/100,0,1)*np.clip((260-y)/120,0,1)
    weight=weight**2*(3-2*weight)
    result=broad.copy()
    tree=cKDTree(p)
    ids=np.flatnonzero(weight>0)
    for i in range(0,len(ids),4096):
        j=ids[i:i+4096]
        d,k=tree.query(rest[j],k=48)
        bandwidth=np.maximum(50*scale,d[:,-1])[:,None]
        r=d/bandwidth
        w=(1-r)**4*(1+4*r)
        shift=np.einsum('ni,nij->nj',w,delta[k])/np.maximum(w.sum(1,keepdims=True),1e-15)
        a=weight[j,None]*np.clip((100*scale-d[:,:1])/(60*scale),0,1)
        result[j]+=a*(rest[j]+shift-result[j])
    return result

def waist_for(key,shape,stock,slots,slot):
    from waist_interface import Waist, boundary, weld
    from shape_prototype import read, HOME
    body=read(shape/'body.npz')
    base=read(HOME/'defaults'/key/'body.npz')
    group=body.get('group')
    if group is None:
        group=read(shape/'fitting-body.npz')['group']
    tri=body['triangles']
    p=body['positions']
    ref=base['positions']
    v=weld(ref)
    top=tri[group=='top']
    common=set(map(tuple,boundary(top,v)[0])) & set(map(tuple,boundary(tri[group=='legs'],v)[0]))
    ids=np.unique(np.asarray(sorted(common),dtype=int))
    if len(ids)<12:raise ValueError('Missing waist boundary')
    pos=ref[ids]
    # Use the stock seam from the resolved source slot. It can have different
    # addresses from the other slot if this race inherits its lower mesh.
    src=np.unique(stock[slots==('top' if slot=='_top' else 'dwn')].reshape(-1,3),axis=0)
    d,j=cKDTree(pos).query(src)
    best=np.argsort(d)[:12]
    if d[best].max()>20 or len(set(j[best]))!=12:raise ValueError('Ambiguous stock waist')
    angles=lambda q:np.arctan2(q[:,2]-pos[:,2].mean(),q[:,0]-pos[:,0].mean())
    order=np.argsort(angles(pos))
    ring=ids[order]
    if any(tuple(sorted((a,b))) not in common for a,b in zip(ring,np.roll(ring,1))):
        raise ValueError('Waist is not a single radial cycle')
    out=Waist.__new__(Waist)
    out.positions=p[ids]
    out.reference=pos
    out.anchors=src[best]
    out.rows=[dict(normal=body['normals'][i].tolist()) for i in ids]
    by_id={i:divmod(k,3) for k,i in enumerate(v[top].ravel())}
    out.addresses=[by_id[i] for i in ids]
    out.paths={}
    for start,i in enumerate(j[best]):
        path=[int(i)]
        cycle=np.roll(order,-np.where(order==i)[0][0])
        for k in cycle[1:]:
            path.append(int(k))
            if k in j[best]:
                end=int(np.where(j[best]==k)[0][0])
                out.paths[start,end]=path
                out.paths[end,start]=path[::-1]
                break
    if len(out.paths)!=24:raise ValueError('Vanilla seam is incomplete')
    return out
