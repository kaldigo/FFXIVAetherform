"""Offline registration of a neutral fitting topology to vanilla smallclothes."""
import numpy as np
from scipy.sparse import coo_matrix,eye,diags
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree
from compare_af_bases import point_triangle,closest_surface

def cross(p,t):
    x,y,z=p[t].transpose(1,0,2)
    return np.cross(y-x,z-x)

def register(p,t,stock,initial):
    # Regularise displacement across each edge. A pure nearest projection folds
    # the inner thighs and collapses several rows at the open ends.
    edge=np.unique(np.sort(np.stack((t,t[:,[1,2,0]]),axis=-1).reshape(-1,2),axis=1),axis=0)
    i,j=edge.T
    adj=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(p),len(p))).tocsr()
    adj+=adj.T
    lap=diags(np.asarray(adj.sum(1)).ravel())-adj
    normal=cross(p,t)
    area2=(normal**2).sum(1)
    def guarded(old,new):
        # Back off the affected neighbourhood only, until every face retains
        # a positive signed area relative to the neutral template.
        alpha=np.ones(len(p))
        for _ in range(40):
            trial=old+(new-old)*alpha[:,None]
            bad=(cross(trial,t)*normal).sum(1)<.08*area2
            if not bad.any():return trial
            alpha[np.unique(t[bad])]*=.5
        return old
    tree=cKDTree(stock.mean(1))
    current=p.copy()
    goal=initial
    for strength,iterations in ((1.8,3),(.45,4),(.06,3)):
        solve=factorized((eye(len(p))+strength*lap).tocsc())
        for _ in range(iterations):
            current=guarded(current,p+solve(goal-p))
            ids=tree.query(current,k=12)[1]
            d,b=point_triangle(current[:,None],stock[ids])
            ix=np.arange(len(ids)),d.argmin(1)
            goal=np.einsum('ni,nij->nj',b[ix],stock[ids[ix]])
    for _ in range(3):
        _,face,bary=closest_surface(current,stock)
        current=guarded(current,np.einsum('ni,nij->nj',bary,stock[face]))
    # Redistribute neighbours tangentially where a direct projection would
    # pinch a triangle. Keep the last valid iterate if a chart cannot close.
    from scipy.optimize import minimize
    reference=current.copy()
    unit=normal/area2[:,None]
    for step in range(160):
        d,face,bary=closest_surface(current,stock)
        if d.max()<.1:break
        fixed=np.einsum('ni,nij->nj',bary,stock[face])
        # Use local variables around constrained vertices to limit cost.
        mask=d>.0001
        for _ in range(2):mask |= (adj@mask.astype(float))>0
        tri_ids=mask[t].any(1)
        tri=t[tri_ids]
        n=unit[tri_ids]
        def energy(x):
            q=fixed.copy()
            q[mask]=x.reshape(-1,3)
            a,b,c=q[tri].transpose(1,0,2)
            deficit=np.minimum(0,(np.cross(b-a,c-a)*n).sum(1)-.14)
            delta=q-fixed
            anchor=q-reference
            weight=1000.
            loss=(delta**2).sum()+.00001*(anchor**2).sum()+weight*(deficit**2).sum()
            grad=delta+.00001*anchor
            adjoint=weight*deficit[:,None]*n
            for i,edge in enumerate((b-c,c-a,a-b)):
                np.add.at(grad,tri[:,i],np.cross(edge,adjoint))
            return loss,2*grad[mask].ravel()
        opt=minimize(energy,current[mask].ravel(),jac=True,method='L-BFGS-B',options={'maxiter':80})
        fixed[mask]=opt.x.reshape(-1,3)
        current=guarded(current,fixed)
    distance,face,bary=closest_surface(current,stock)
    return current,distance,face,bary
