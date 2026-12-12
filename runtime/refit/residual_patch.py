"""Experimental local repair for residual crossings and reversed triangles."""
import numpy as np
from v4_deformation import face_cross
from v4_ring_contact import strict_crossing
from v4_overlap import face_zones


def propose(m,z,features,final,addresses,rigid):
    t=m['triangles']
    neutral=m['position']
    fz=face_zones(m,z)
    ext=addresses['crossings'][addresses['exterior']]
    flags=np.flatnonzero(addresses['orientation'])
    if not len(ext)+len(flags):
        return final
    def flags_for(x):
     return (face_cross(neutral,t)*face_cross(x,t)).sum(1)<=0
    def cross(x):
     return strict_crossing(x[t[ext[:,0]]],x[t[ext[:,1]]])

    from v4_layer_barrier import axes,gaps
    from v4_local_contact import normal
    from v4_quality import compute_seams
    _,(owner,alias,seam)=compute_seams(m,dict(position=final,triangles=t))

    from v4_ring_contact import new_layer_pairs
    from v4_local_contact import packed
    from scipy.optimize import minimize
    from scipy.sparse import coo_matrix
    from time import perf_counter
    start=perf_counter()
    weld=np.unique(np.c_[m['flatPosition'],neutral].round(4),axis=0,return_inverse=True)[1][t]
    before=set(map(tuple,addresses['crossings']))
    skin=np.array([features['materialRoles'][str(int(k))]['role']=='skin' for k in m['sourceMaterial']])[m['sourceFace']]
    locked=np.unique(alias[t[skin|np.isin(fz,rigid)]])
    ref=normal(neutral[t])
    q=alias[t]
    def pairs_changed(y):
     changed=np.flatnonzero((y[t]!=final[t]).any((1,2)))
     hits=new_layer_pairs(y,t,weld,neutral,neutral,changed)
     return np.asarray([p for p in hits if tuple(p) not in before],int).reshape(-1,2)
    def solve(x,targets,ff,margin=.15,mode=0):
     seeds=np.unique(q[np.r_[targets.ravel(),ff]])
     free=np.setdiff1d(seeds,locked)
     if not len(free):return x
     local=np.full(len(owner),-1)
     local[free]=np.arange(len(free))
     y=x.copy()
     for k in range(7):
        rows=[];cols=[];vals=[];bounds=[]
        def add(I,G,B):
            n=len(I)
            v=local[I]
            sel=v>=0
            R=np.broadcast_to(np.arange(len(bounds),len(bounds)+n)[:,None],v.shape)
            rows.extend(np.repeat(R[sel],3))
            cols.extend((3*v[sel,None]+np.arange(3)).ravel())
            vals.extend(G[sel].ravel())
            bounds.extend(B)
        if len(targets):
            a,b=y[t[targets]].transpose(1,0,2,3)
            axis=axes(a,b)
            gap=gaps(a,b,axis)
            gap[np.linalg.norm(axis,axis=2)<.98]=-np.inf
            ia,ib=targets.T
            if not mode:
                prior=neutral[t[targets]].transpose(1,0,2,3)
                ax=axes(*prior);g=gaps(*prior,ax)
                vec=ax[np.arange(len(ia)),g.argmax(1)]
                gap[(axis@vec[:,:,None]).squeeze(2)<0]=-np.inf
            n=axis[np.arange(len(ia)),gap.argmax(1)]
            I=np.stack([np.repeat(t[ia],3,axis=1),np.tile(t[ib],(1,3))],axis=2).reshape(-1,2)
            N=np.repeat(n,9,axis=0)
            B=.003-((x[I[:,0]]-x[I[:,1]])*N).sum(1)
            add(alias[I],np.stack([N,-N],1),B)
        if len(ff):
            v=y[t[ff]]
            n=ref[ff]
            grad=np.cross(np.roll(v,-1,axis=1)-np.roll(v,1,axis=1),n[:,None,:])
            area=(face_cross(y,t[ff])*n).sum(1)
            goal=margin*np.linalg.norm(face_cross(neutral,t[ff]),axis=1)
            scale=np.maximum(np.linalg.norm(grad,axis=(1,2)),1.e-10)
            B=(goal-area+((v-x[t[ff]])*grad).sum((1,2)))/scale
            add(q[ff],grad/scale[:,None,None],B)
        C=coo_matrix((vals,(rows,cols)),shape=(len(bounds),len(free)*3)).tocsr()
        def objective(u):
            short=np.minimum(C@u-bounds,0.)
            return .5*(u@u+1.e4*(short@short)),u+1.e4*(C.T@short)
        opt=minimize(objective,(y[owner[free]]-x[owner[free]]).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-12))
        step=np.zeros_like(x[owner]);step[free]=opt.x.reshape(-1,3)
        y=x+step[alias]
        if k>=2 and not flags_for(y)[ff].any() and not strict_crossing(y[t[targets[:,0]]],y[t[targets[:,1]]]).any():break
     return packed(y)

    targets,ff=ext,flags
    for k in range(8):
        y=solve(final,targets,ff)
        extra=pairs_changed(y)
        bad=np.setdiff1d(np.flatnonzero(flags_for(y)),flags)
        delta=np.linalg.norm(y-final,axis=1)
        print('Local solve',k,'remaining',cross(y).sum(),flags_for(y).sum(),'new',len(extra),'step',delta.max(),flush=True)
        if not len(extra) and not len(bad):
            if delta.max()<=2. and not flags_for(y).any() and not cross(y).any():
                return y
            break
        nt=np.unique(np.vstack([targets,extra]),axis=0)
        nf=np.union1d(ff,bad)
        if len(nt)==len(targets) and len(nf)==len(ff):
            break
        targets,ff=nt,nf
    return final
