"""Add exact triangle separation constraints using the original layer order."""
import numpy as np
from scipy.sparse import coo_matrix
from zone_solve import triangle_frames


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
