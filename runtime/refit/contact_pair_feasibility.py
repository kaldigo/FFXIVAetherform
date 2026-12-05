"""Prove incompatible two-point contact halfspaces before iterative solving.

An incompatible full morph step needs a smaller continuation step. This changes
neither geometric tolerances nor the original source/target constraints.
"""
import numpy as np
from scipy.optimize import linprog

def incompatible_pair(C,bounds,source,current,initial,tolerance=1e-3):
    C=C.tocsr();groups={}
    for row in np.flatnonzero((np.diff(C.indptr)>0)&(np.diff(C.indptr)<=6)):
        lo,hi=C.indptr[row:row+2];columns=C.indices[lo:hi];vertices=np.unique(columns//3)
        if len(vertices)!=2:continue
        values=np.zeros((2,3));which=np.searchsorted(vertices,columns//3);np.add.at(values,(which,columns%3),C.data[lo:hi]);size=np.linalg.norm(values[0])
        if size<1e-12 or np.linalg.norm(values.sum(0))>1e-10:continue
        groups.setdefault(tuple(map(int,vertices)),[]).append((int(row),values[0]/size,float(bounds[row])/size))
    tested=0
    for (a,b),rows in groups.items():
        if len(rows)<2 or max(row[2] for row in rows)<=tolerance:continue
        normal=np.asarray([row[1] for row in rows]);minimum=np.asarray([row[2] for row in rows]);candidates=[source[a]-source[b],current[a]-current[b],initial[a]-initial[b]]
        candidates.append(normal.sum(0)*max(np.linalg.norm(candidates[0]),1.))
        if any(np.all(normal@candidate>=minimum-1e-9) for candidate in candidates):continue
        tested+=1
        answer=linprog([0.,0.,0.,1.],A_ub=np.c_[-normal,-np.ones(len(rows))],b_ub=-minimum,bounds=[(None,None)]*3+[(0,None)],method='highs',options=dict(time_limit=1.,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        if not answer.success or answer.fun<=tolerance:continue
        dual=-answer.ineqlin.marginals;balance=np.linalg.norm(normal.T@dual)
        if balance>1e-8 or minimum@dual<=tolerance:continue
        selected=np.flatnonzero(dual>1e-8)
        return dict(vertices=[a,b],minimumMaximumDeficitMm=float(answer.fun),rows=[rows[k][0] for k in selected],weights=dual[selected].tolist(),certificateBalance=float(balance),certificateGapMm=float(minimum@dual),testedPairs=tested,requiresSmallerMorphStep=True,clearanceBoundsChanged=False)
    return None
