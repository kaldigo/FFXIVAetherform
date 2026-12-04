"""Add exact triangle separation constraints using the original layer order."""
import numpy as np
from scipy.sparse import coo_matrix
from zone_solve import triangle_frames


def finite_contact_rows(p,q,t,pairs,skin,clearance=.01,ordering=None):
    """Clip contact witnesses to the host, retaining source separation order."""
    from zone_contact_geometry import barycentric
    vertices=[];coefficients=[];bounds=[];ordering={} if ordering is None else ordering
    def clip(host_at_child):
        polygon=list(np.eye(3))
        for k in range(3):
            previous=polygon;polygon=[]
            if not previous:break
            last=previous[-1];dl=float(last@host_at_child[:,k])
            for point in previous:
                d=float(point@host_at_child[:,k])
                if (d>=0)!=(dl>=0):polygon.append(last+(point-last)*dl/(dl-d))
                if d>=0:polygon.append(point)
                last,dl=point,d
        return polygon
    directed=[]
    for first,second in pairs:
        if skin[first]:directed.append((second,first))
        elif skin[second]:directed.append((first,second))
        else:directed.append((first,second))
    for child,host in directed:
        a,b=q[t[child]],q[t[host]]
        n=np.cross(b[1]-b[0],b[2]-b[0]);length=np.linalg.norm(n)
        if length<1e-12:continue
        n/=length
        source_a=p[t[child]];source_b=p[t[host]]
        host_at_child=np.stack([barycentric(point,b) for point in a]);polygon=clip(host_at_child)
        if not polygon:continue
        key=(int(child),int(host))
        if key not in ordering:
            source_n=np.cross(source_b[1]-source_b[0],source_b[2]-source_b[0]);source_n/=max(np.linalg.norm(source_n),1e-20)
            source_polygon=clip(np.stack([barycentric(point,source_b) for point in source_a]))
            depth=np.array([(bc@source_a-source_b[0])@source_n for bc in source_polygon])
            if len(depth) and depth.min()>=-1e-7 and depth.max()>1e-7:sign=1.
            elif len(depth) and depth.max()<=1e-7 and depth.min()<-1e-7:sign=-1.
            else:
                # Disjoint source projections establish no normal-side order.
                # Choose the shortest separating move once, then retain it.
                current=np.array([(bc@a-b[0])@n for bc in polygon])
                sign=1. if -current.min()<=current.max() else -1.
            ordering[key]=sign
        n*=ordering[key]
        for bc in polygon:
            hb=bc@host_at_child
            vertices.append(np.r_[t[child],t[host]])
            coefficients.append(np.r_[bc,-hb][:,None]*n)
            source_distance=np.linalg.norm(bc@source_a-hb@source_b)
            bounds.append(0. if source_distance<1e-3 else clearance)
    if not vertices:return None
    v=np.asarray(vertices);value=np.asarray(coefficients)
    C=coo_matrix((value.ravel(),(np.repeat(np.arange(len(v)),18),(v[:,:,None]*3+np.arange(3)).ravel())),shape=(len(v),3*len(p))).tocsr()
    return C,np.asarray(bounds)


def separation_rows(p,q,t,pairs,frame=None,numerical_floor=False):
    if not len(pairs):return None,dict(sourceOrderedPairs=0,existingOrCoplanarPairs=0)
    pairs=np.asarray(pairs,int);a,b=p[t[pairs[:,0]]],p[t[pairs[:,1]]];ea=np.roll(a,-1,axis=1)-a;eb=np.roll(b,-1,axis=1)-b
    na=np.cross(ea[:,0],ea[:,1]);nb=np.cross(eb[:,0],eb[:,1])
    # Coplanar source triangles need in-plane edge normals as well. Their
    # face normals and edge-cross-edge axes alone cannot detect source order.
    axes=np.concatenate([na[:,None],nb[:,None],np.cross(ea[:,:,None],eb[:,None,:]).reshape(-1,9,3)],axis=1)
    # The final independent-layer operator owns coplanar contact repair.
    # Keep earlier scaffold/skin passes numerically stable; changing their
    # underdetermined planes can seed different folds before that operator.
    if numerical_floor:
        axes=np.concatenate([axes,np.cross(na[:,None],ea),np.cross(nb[:,None],eb)],axis=1)
    length=np.linalg.norm(axes,axis=2);axes/=np.maximum(length[:,:,None],1e-12)
    pa=np.einsum('fij,fkj->fki',a,axes);pb=np.einsum('fij,fkj->fki',b,axes)
    positive=pa.min(2)-pb.max(2);negative=pb.min(2)-pa.max(2);gap=np.where(length>1e-10,np.maximum(positive,negative),-np.inf);best=gap.argmax(1)
    order_tolerance=1e-9 if numerical_floor else 1e-6
    best=np.where(gap[:,0]>order_tolerance,0,best);best=np.where(gap[:,1]>order_tolerance,1,best)
    ids=np.arange(len(pairs));good=gap[ids,best]>order_tolerance
    if numerical_floor:
        # Authored layers can meet with exactly zero rest clearance. They have
        # a valid supporting plane even though there is no positive air gap.
        # Excluding these contacts leaves a crossing that the repair never owns.
        touching=~good&(gap[ids,best]>=-1e-7)
        good|=touching
    selected=pairs[good];axis=axes[ids,best][good];axis*=np.where(positive[ids,best][good]>=negative[ids,best][good],1.,-1.)[:,None]
    if not len(selected):return None,dict(sourceOrderedPairs=0,existingOrCoplanarPairs=len(pairs))
    # One assembly frame keeps neighbouring separation planes compatible.
    # Independent rotations of already bent triangles can create contradictory
    # planes even though the original pair ordering has a feasible embedding.
    if frame is not None:
        frame=np.asarray(frame)
        axis=axis@frame.T if frame.ndim==2 else np.einsum('nij,nj->ni',frame[good],axis)
    ia=np.repeat(t[selected[:,0]],3,axis=1).ravel();ib=np.tile(t[selected[:,1]],(1,3)).ravel();n=np.repeat(axis,9,axis=0)
    vertices=np.c_[ia,ib];columns=(vertices[:,:,None]*3+np.arange(3)).ravel();values=np.stack([n,-n],axis=1).ravel()
    C=coo_matrix((values,(np.repeat(np.arange(len(ia)),6),columns)),shape=(len(ia),3*len(p))).tocsr()
    # Ten microns is a numerical separation tolerance, not garment thickness.
    clearance=np.full(int(good.sum()),.01) if numerical_floor else np.minimum(gap[ids,best][good],.01)
    bound=np.repeat(clearance,9)
    return (C,bound),dict(sourceOrderedPairs=len(selected),existingOrCoplanarPairs=int((~good).sum()),constraints=len(bound),numericalClearanceMm=.01,sourceOrderToleranceMm=order_tolerance,numericalFloorApplied=numerical_floor)
