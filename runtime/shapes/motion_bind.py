"""Recalibrate close clothing on the baked AF joint centres, retaining the garment palette."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation
import copy
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def follow_attachments(mesh,surface,normals):
    """Apply after recalibration. Preserve skin, UVs and topology. Use garment palette indices."""
    x,t=mesh.x,mesh.t
    result=copy.copy(mesh)
    result.idx=mesh.idx.copy()
    result.w=mesh.w.copy()
    dense=np.zeros((len(x),len(mesh.palette)))
    np.add.at(dense,(np.arange(len(x))[:,None],mesh.idx),mesh.w)
    _,alias=np.unique(x.round(3),axis=0,return_inverse=True)
    alias=alias.ravel()
    e=alias[t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)]
    _,labels=connected_components(coo_matrix((np.ones(len(e)),e.T),shape=(alias.max()+1,)*2),directed=False)
    labels=labels[alias]
    for group in np.unique(labels):
        ids=np.flatnonzero(labels==group)
        points=x[ids]
        if len(ids)<8 or np.ptp(points,0).max()>60 or np.ptp(dense[ids],0).max()>.45:
            continue
        host=t[labels[t[:,0]]!=group]
        if not len(host):
            continue
        tri=x[host]
        distance,face,bary,*_=surface(points,tri,normals(tri))
        span=np.median(distance)
        if distance.min()>1 or span<3:
            continue
        roots=distance<=distance.min()+1
        if np.ptp(points[roots],0).max()>np.ptp(points,0).max()*.65:
            continue
        mapped=np.einsum('ij,ijk->ik',bary,dense[host[face]])
        anchor=np.average(mapped,axis=0,weights=np.exp(-(distance-distance.min())/.5))
        blend=np.clip((distance/span-.4)/1.1,0,1)[:,None]
        blend=blend**2*(3-2*blend)
        mixed=anchor*(1-blend)+dense[ids]*blend
        idx=np.argsort(-mixed,axis=1)[:,:mesh.idx.shape[1]]
        values=np.take_along_axis(mixed,idx,axis=1)
        values*=255/values.sum(1,keepdims=True)
        floor=np.floor(values)
        rank=np.argsort(np.argsort(-(values-floor),axis=1,kind='stable'),axis=1)
        result.idx[ids]=idx
        result.w[ids]=(floor+(rank<(255-floor.sum(1))[:,None]))/255
    return result

def read(meta):
    return json.loads(meta.read_bytes())


def meshes(meta):
    s=read(meta); raw=Path(s['sourcePath']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=s['sha256'].lower():raise ValueError('MDL changed '+str(meta))
    for m in s['levels'][0]['meshes']:
        if not m['indexCount']:continue
        def col(k):
            f=next(q for q in m['fields'] if q['usage']==k and q['usageIndex']==0)
            dtype,n={2:('<f4',3),14:('<f2',4),5:('u1',4),8:('u1',4),17:('u1',8)}[f['type']]
            return np.ndarray((m['vertexCount'],n),dtype,raw,f['offset'],(f['stride'],np.dtype(dtype).itemsize))
        x=col(0).astype(float)*1000
        t=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3).astype(int)
        w=col(1)/255.;idx=col(2).astype(int)
        idx[w==0]=0

        yield SimpleNamespace(x=x,t=t,w=w,idx=idx,palette=m['palette'],skin='b0001' in m['material'],id=m['id'])

def weights_full(m):
 z=np.zeros((len(m.x),len(N)))
 np.add.at(z,(np.arange(len(m.x))[:,None],np.array([N.index(k) for k in m.palette])[m.idx]),m.w)
 return z
def recalibrate(m,skin,bind,surface,normals):
 # Fit skinning to independent signed rotations about anatomical pivots.
 # Preserve the original bone palette, 8-influence limit and split-vertex joins.
 q=skin.x[skin.t];d,f,bc,*_=surface(m.x,q,normals(q));tri=skin.t[f]
 base=weights_full(m);sw=weights_full(skin)
 near=np.clip((15-d)/10,0,1)
 joints=[i for i,k in enumerate(N) if k.startswith(('j_sebo','j_sako','j_ude','j_te_','j_mune','j_kosi','j_asi_a','j_kubi'))]
 desc=np.eye(len(N))
 for i,p in enumerate(P):
  if p>=0:desc[i]+=desc[p]
 desc=desc[:,joints];cent=bind[joints,:3,3]
 # The target tracks a barycentric skin point plus a rotated rest offset.
 # Finite basis rotations generate the same LS normal equations as their
 # stacked displacement vectors. Distinct same-position skin weights retained.
 b=sw@desc
 R=Rotation.from_rotvec(np.vstack([np.eye(3),-np.eye(3)])*.35).as_matrix()-np.eye(3)
 scale=np.sqrt(np.sum(R[:,:,0]**2))
 mapped=np.einsum('ij,ijk->ik',bc,sw[tri])
 X=m.x[:,None,:]-cent
 foot=np.einsum('ij,ijk->ik',bc,q[f])
 Y=np.einsum('ij,ijk,ijl->ikl',bc,b[tri],q[f])- (mapped@desc)[:,:,None]*cent
 Y+=(mapped@desc)[:,:,None]*(m.x-foot)[:,None,:]
 ans=base.copy()
 for v in np.flatnonzero(near>0):
  ids=np.flatnonzero(base[v]>0)
  if len(ids)<2:continue
  H=(desc[ids,:,None]*X[v]).reshape(len(ids),-1).T*scale
  # Penalise large weight changes and keep total weight at one.
  A=np.vstack([H,10*np.eye(len(ids)),np.full((1,len(ids)),1000.)])
  rhs=np.r_[Y[v].ravel()*scale,10*base[v,ids],1000.]
  fit=nnls(A,rhs)[0];fit/=fit.sum()
  ans[v,ids]+=near[v]*(fit-base[v,ids])
 _,g=np.unique(np.c_[m.x.round(4),base],axis=0,return_inverse=True);g=g.ravel()
 mean=np.zeros_like(ans);np.add.at(mean,g,ans);ans=mean[g]/np.bincount(g)[g,None]
 obj=copy.copy(m)
 idx=np.array([N.index(k) for k in m.palette])[m.idx]
 val=np.take_along_axis(ans,idx,1)*(m.w>0)*255
 z=np.floor(val+1e-8);rank=np.argsort(np.argsort(-(val-z),axis=1,kind='stable'),axis=1)
 obj.w=(z+(rank<(255-z.sum(1))[:,None]))/255
 assert np.allclose(obj.w.sum(1),1) and not np.any(obj.w[m.w==0])
 return obj

def run(folder):
    global N, P
    engine=Path(read(folder/'request.json')['engine'])
    sys.path[:0]=[str(folder),str(engine/'solver-libraries'),str(engine)]
    from v4_deformation import surface,normals
    binding=read(folder/'motion_bind.json')
    N,P=binding['Names'],binding['Parents']
    bind=np.zeros((len(N),4,4))
    bind[:,:3,3]=binding['points']
    skin=next(m for m in meshes(folder/'motion_skin/snapshot.json') if m.skin)
    rows=[]
    draws=list(meshes(folder/'motion_cloth/snapshot.json'))
    # A UV split may put two copies of an identical seam in different
    # draw calls. Never recalibrate the fabric half of a shared skin join.
    joins={tuple(p) for draw in draws if draw.skin for p in draw.x.round(3)}
    for m in draws:
        if m.skin or m.w.shape[1]!=8:
            continue
        # No pose targets for equipment-specific bones. Keep their rows intact.
        extra=np.array([k not in N for k in m.palette])
        protected=extra[m.idx].any(axis=1)
        if joins:
            protected |= np.array([tuple(p) in joins for p in m.x.round(3)])
        m.palette=[k if k in N else 'j_sebo_c' for k in m.palette]
        out=follow_attachments(recalibrate(m,skin,bind,surface,normals),surface,normals)
        values=np.rint(out.w*255).astype(int)
        changed=np.any((values!=np.rint(m.w*255))|(out.idx!=m.idx),axis=1)
        ids=np.flatnonzero(changed&~protected)
        if len(ids):
            rows.extend(np.column_stack((np.full(len(ids),m.id),ids,values[ids],out.idx[ids])).tolist())
    (folder/'motion_rows.json').write_text(json.dumps(rows))

if __name__=='__main__':
    run(Path(__file__).resolve().parent)
