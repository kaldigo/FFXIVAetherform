"""Vectorized extraction of two-point contact certificates; same physical rules."""
import numpy as np
from scipy.optimize import linprog

def incompatible_pair(C,bounds,source,current,initial,tolerance=1e-3):
    C=C.tocsr();length=np.diff(C.indptr);rows=np.flatnonzero((length>0)&(length<=6))
    if not len(rows):return None
    offset=np.arange(6);live=offset[None]<length[rows,None];at=C.indptr[rows,None]+np.minimum(offset[None],length[rows,None]-1)
    columns=C.indices[at];values=np.where(live,C.data[at],0.);vertices=columns//3;a=vertices[:,0];b=vertices[np.arange(len(rows)),length[rows]-1]
    paired=(a!=b)&((~live)|(vertices==a[:,None])|(vertices==b[:,None])).all(1)
    rows=rows[paired];columns=columns[paired];values=values[paired];vertices=vertices[paired];a=a[paired];b=b[paired]
    if not len(rows):return None
    first=np.stack([np.where((vertices==a[:,None])&(columns%3==axis),values,0.).sum(1) for axis in range(3)],axis=1)
    total=np.stack([np.where(columns%3==axis,values,0.).sum(1) for axis in range(3)],axis=1);size=np.linalg.norm(first,axis=1);valid=(size>1e-12)&(np.linalg.norm(total,axis=1)<=1e-10)
    rows=rows[valid];a=a[valid];b=b[valid];normal=first[valid]/size[valid,None];minimum=np.asarray(bounds)[rows]/size[valid]
    if not len(rows):return None
    key=a.astype(np.int64)*len(source)+b;_,first_index,group,count=np.unique(key,return_index=True,return_inverse=True,return_counts=True);groups=len(first_index)
    highest=np.full(groups,-np.inf);np.maximum.at(highest,group,minimum)
    candidates=np.stack([source[a]-source[b],current[a]-current[b],initial[a]-initial[b]],axis=1)
    summed=np.zeros((groups,3));np.add.at(summed,group,normal);fourth=summed[group]*np.maximum(np.linalg.norm(candidates[:,0],axis=1),1.)[:,None];candidates=np.concatenate([candidates,fourth[:,None]],axis=1)
    satisfied=np.einsum('ni,nki->nk',normal,candidates)>=minimum[:,None]-1e-9;proof=np.ones((groups,4),bool);np.logical_and.at(proof,group,satisfied)
    uncertain=(count>=2)&(highest>tolerance)&~proof.any(1);order=np.argsort(first_index);tested=0
    for label in order[uncertain[order]]:
        selected=np.flatnonzero(group==label);n=normal[selected];target=minimum[selected];tested+=1
        answer=linprog([0.,0.,0.,1.],A_ub=np.c_[-n,-np.ones(len(selected))],b_ub=-target,bounds=[(None,None)]*3+[(0,None)],method='highs',options=dict(time_limit=1.,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        if not answer.success or answer.fun<=tolerance:continue
        dual=-answer.ineqlin.marginals;balance=np.linalg.norm(n.T@dual)
        if balance>1e-8 or target@dual<=tolerance:continue
        support=np.flatnonzero(dual>1e-8);start=selected[0]
        return dict(vertices=[int(a[start]),int(b[start])],minimumMaximumDeficitMm=float(answer.fun),rows=rows[selected[support]].tolist(),weights=dual[support].tolist(),certificateBalance=float(balance),certificateGapMm=float(target@dual),testedPairs=tested,requiresSmallerMorphStep=True,clearanceBoundsChanged=False)
    return None
