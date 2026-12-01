"""Bounded layer quadratic retaining feasible progress for the geometry audit."""
import numpy as np
from scipy.sparse.linalg import factorized


def quadratic(Q,C,b,tolerance,maximum_iterations,state=None,row_keys=None):
    state={} if state is None else state;rho=float(state.get('rho',2.));ctc=C.T@C;solve=factorized((Q+rho*ctc).tocsc());x=state.get('x',np.zeros(Q.shape[0])).copy()
    if len(x)!=Q.shape[0]:x=np.zeros(Q.shape[0])
    keys=np.arange(len(b)) if row_keys is None else np.asarray(row_keys);u=np.zeros(len(b))
    if 'keys' in state:
        _,a,c=np.intersect1d(keys,state['keys'],return_indices=True);u[a]=state['u'][c]
    z=np.maximum(C@x+u,b);best=x.copy();best_violation=float(np.maximum(b-C@x,0).max(initial=0));best_u=u.copy();best_rho=rho;converged=False
    for iteration in range(1,maximum_iterations+1):
        x=solve(rho*(C.T@(z-u)));ax=C@x;old=z;z=np.maximum(ax+u,b);u+=ax-z
        primal=float(abs(ax-z).max(initial=0));dual=float(abs(rho*(C.T@(z-old))).max(initial=0));violation=float(np.maximum(b-ax,0).max(initial=0))
        if violation<best_violation or (violation<=tolerance and float(x@(Q@x))<float(best@(Q@best))):best=x.copy();best_u=u.copy();best_rho=rho;best_violation=violation
        if primal<tolerance and dual<tolerance:best=x.copy();best_u=u.copy();best_rho=rho;best_violation=violation;converged=True;break
        if iteration%100==0:print('zone layers',iteration,'violation',violation,'dual',dual,flush=True)
        if iteration%50==0:
            new=float(np.clip(rho*2 if primal>5*dual else rho/2 if dual>5*primal else rho,1/1024,1024))
            if new!=rho:u*=rho/new;rho=new;solve=factorized((Q+rho*ctc).tocsc())
    if not np.isfinite(best).all():raise ValueError('Nonfinite layer quadratic')
    state.update(x=best.copy(),u=best_u,keys=keys.copy(),rho=best_rho,converged=converged,retainedViolation=best_violation)
    return best,iteration,primal,dual
