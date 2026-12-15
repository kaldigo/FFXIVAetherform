"""AABB-complete triangle crossing checks, including coplanar overlap."""
import numpy as np
from scipy.spatial import cKDTree


def segment_hit(a,b,tri,tolerance):
    direction=b-a;e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
    h=np.cross(direction,e2);det=np.sum(e1*h,axis=1);good=abs(det)>tolerance
    inv=np.zeros(len(det));inv[good]=1/det[good]
    s=a-tri[:,0];u=np.sum(s*h,axis=1)*inv;q=np.cross(s,e1)
    v=np.sum(direction*q,axis=1)*inv;t=np.sum(e2*q,axis=1)*inv
    return good&(u>=-tolerance)&(v>=-tolerance)&(u+v<=1+tolerance)&(t>=-tolerance)&(t<=1+tolerance)


def paired_intersections(a,b,tolerance=1e-8):
    hit=np.zeros(len(a),bool)
    for i,j in ((0,1),(1,2),(2,0)):
        hit|=segment_hit(a[:,i],a[:,j],b,tolerance)
        hit|=segment_hit(b[:,i],b[:,j],a,tolerance)
    n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);length=np.linalg.norm(n,axis=1)
    plane=np.max(abs(np.einsum('fij,fj->fi',b-a[:,:1],n)),axis=1)/np.maximum(length,1e-30)
    other=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]);parallel=np.linalg.norm(np.cross(n,other),axis=1)<tolerance*length*np.linalg.norm(other,axis=1)
    coplanar=np.flatnonzero(~hit & parallel & (plane<tolerance));axes=np.array([[1,2],[0,2],[0,1]])
    for start in range(0,len(coplanar),8192):
        ids=coplanar[start:start+8192];axis=axes[np.argmax(abs(n[ids]),axis=1)]
        p=np.take_along_axis(a[ids],axis[:,None,:],axis=2);q=np.take_along_axis(b[ids],axis[:,None,:],axis=2)
        edge=np.concatenate([np.roll(p,-1,axis=1)-p,np.roll(q,-1,axis=1)-q],axis=1)
        direction=np.stack([-edge[:,:,1],edge[:,:,0]],axis=2)
        x=np.einsum('nvi,nei->nev',p,direction);y=np.einsum('nvi,nei->nev',q,direction)
        separated=(x.max(2)<y.min(2)-tolerance)|(y.max(2)<x.min(2)-tolerance)
        hit[ids]=~separated.any(1)
    return hit


def self_crossings(tri, faces, tolerance, *, moving=None, test=None):
    """Traverse overlapping boxes once per unordered pair of subtrees."""
    count = len(tri)
    if not count or (moving is not None and not moving.any()):
        return np.empty((0,2),dtype=int)
    # Spatial order affects work only. Every nonempty leaf is a native face.
    order = cKDTree(tri.mean(1), leafsize=2).indices
    size = 1 << (count-1).bit_length()
    slots = np.arange(count)*size//count
    index = np.full(size, -1, dtype=int)
    index[slots] = order
    low = np.full((3,size), np.inf)
    high = np.full((3,size), -np.inf)
    low[:,slots] = tri.min(1)[order].T
    high[:,slots] = tri.max(1)[order].T
    levels = [(low,high)]
    while low.shape[1] > 1:
        low = np.minimum(low[:,::2],low[:,1::2])
        high = np.maximum(high[:,::2],high[:,1::2])
        levels.append((low,high))

    result = []
    stack = [(len(levels)-1, np.array([0]), np.array([0]))]
    while stack:
        level, a, b = stack.pop()
        if level:
            lo, hi = levels[level-1]
            # Split batches before expansion to bound scratch memory on folds.
            for start in range(0,len(a),65536):
                i = np.repeat(a[start:start+65536]*2,4).reshape(-1,4)
                j = np.repeat(b[start:start+65536]*2,4).reshape(-1,4)
                i[:,2:] += 1
                j[:,1::2] += 1
                i,j = i.ravel(),j.ravel()
                keep = i <= j if level > 1 else i < j
                for axis in range(3):
                    keep &= lo[axis,i] <= hi[axis,j] + tolerance
                    keep &= lo[axis,j] <= hi[axis,i] + tolerance
                if keep.any():
                    stack.append((level-1,i[keep],j[keep]))
            continue
        left,right = index[a],index[b]
        i,j = np.minimum(left,right),np.maximum(left,right)
        if moving is not None:
            active = moving[i] | moving[j]
            i,j = i[active],j[active]
        shared = np.any(faces[i,:,None] == faces[j,None,:], axis=(1,2))
        i,j = i[~shared],j[~shared]
        for start in range(0,len(i),16384):
            x,y = i[start:start+16384],j[start:start+16384]
            hit = (paired_intersections(tri[x],tri[y],tolerance) if test is None
                   else test(tri[x],tri[y]))
            if hit.any():
                result.append(np.column_stack((x[hit],y[hit])))
    if not result:
        return np.empty((0,2),dtype=int)
    pairs = np.concatenate(result)
    return pairs[np.lexsort((pairs[:,1],pairs[:,0]))]



def crossing_pairs(a,b,self_faces=None,tolerance=1e-8):
    if not len(a) or not len(b):
        return np.empty((0,2),dtype=int)
    if self_faces is not None and a is b:
        return self_crossings(a,self_faces,tolerance)
    centres=b.mean(1)
    radius=np.linalg.norm(b-centres[:,None],axis=-1).max(1)
    ca=a.mean(1)
    ra=np.linalg.norm(a-ca[:,None],axis=-1).max(1)
    amin,amax=a.min(1),a.max(1)
    bmin,bmax=b.min(1),b.max(1)
    # Each bucket's sphere encloses all of its triangles. A large panel
    # must not expand the query for every unrelated pair of small faces.
    labels=np.floor(np.log2(np.maximum(radius,1.e-12))).astype(int)
    result=[]
    for label in np.unique(labels):
        ids=np.flatnonzero(labels==label)
        tree=cKDTree(centres[ids])
        reach=ra+radius[ids].max()+tolerance
        # Bound temporary index arrays even if a face spans the whole body.
        start=0
        while start<len(a):
            end=min(start+1024,len(a))
            counts=tree.query_ball_point(ca[start:end],reach[start:end],return_length=True)
            if counts.sum()>250000:
                end=start+max(1,int(np.searchsorted(counts.cumsum(),250000)))
                counts=counts[:end-start]
            ia=np.repeat(np.arange(start,end),counts)
            rows=tree.query_ball_point(ca[start:end],reach[start:end]) if len(ia) else []
            start=end
            if not len(ia):
                continue
            ib=ids[np.concatenate(rows).astype(int)]
            if self_faces is not None:
                keep=ia<ib
                ia,ib=ia[keep],ib[keep]
            use=np.all(amin[ia]<=bmax[ib]+tolerance,axis=1)&np.all(bmin[ib]<=amax[ia]+tolerance,axis=1)
            ia,ib=ia[use],ib[use]
            if self_faces is not None and len(ia):
                shared=np.any(self_faces[ia,:,None]==self_faces[ib,None,:],axis=(1,2))
                ia,ib=ia[~shared],ib[~shared]
            if len(ia):
                hit=paired_intersections(a[ia],b[ib],tolerance)
                if hit.any():
                    result.append(np.column_stack((ia[hit],ib[hit])))
    if not result:
        return np.empty((0,2),dtype=int)
    pairs=np.concatenate(result)
    return pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
