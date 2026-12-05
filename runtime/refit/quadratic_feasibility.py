"""Minimum weighted L1 feasibility correction without relaxing inequality rows."""
import numpy as np


def feasible_polish(Q,C,b,x,time_limit=None,feasibility_tolerance=1e-9):
    from scipy.sparse import csr_matrix,eye,hstack,vstack
    from scipy.optimize import linprog
    n=len(x);I=eye(n,format='csr');zero=csr_matrix(C.shape)
    A=vstack([hstack([-C,zero]),hstack([I,-I]),hstack([-I,-I])],format='csr')
    rhs=np.r_[C@x-b,np.zeros(2*n)];weight=np.sqrt(np.maximum(Q.diagonal(),1e-12));weight/=max(float(np.median(weight)),1e-12)
    options={'primal_feasibility_tolerance':feasibility_tolerance,'dual_feasibility_tolerance':feasibility_tolerance}
    if time_limit is not None:options['time_limit']=time_limit
    result=linprog(np.r_[np.zeros(n),weight],A_ub=A,b_ub=rhs,bounds=[(None,None)]*n+[(0,None)]*n,method='highs',options=options)
    if not result.success:return x,dict(applied=False,status=int(result.status),reason=result.message)
    correction=result.x[:n];candidate=x+correction
    violation=float(np.maximum(b-C@candidate,0).max(initial=0))
    return candidate,dict(applied=True,status=0,maximumCorrection=float(abs(correction).max(initial=0)),rmsCorrection=float(np.sqrt(np.mean(correction**2))),maximumViolation=violation)
