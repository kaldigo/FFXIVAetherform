"""Bounded layer quadratic retaining feasible progress for the geometry audit."""
import numpy as np
from scipy.sparse.linalg import factorized
from quadratic_feasibility import feasible_polish


def working_quadratic(Q,C,b,tolerance,maximum_iterations,state=None,row_keys=None):
    """Grow a working set, checking every inequality after each solve.

    Feasibility of all rows is required before returning. Inactive inequalities
    have zero multipliers, so a converged feasible subproblem solves the same
    full convex quadratic. A bounded fallback uses the original full system.
    """
    state={} if state is None else state;keys=np.arange(len(b)) if row_keys is None else np.asarray(row_keys);active=b>0
    if 'keys' in state:
        _,indices,_=np.intersect1d(keys,state['keys'],return_indices=True);active[indices]=True
    if not active.any():
        state.update(converged=True,retainedViolation=0.,workingSetRounds=0,activeConstraints=0,fullConstraints=len(b));return np.zeros(Q.shape[0]),0,0.,0.
    total=0
    for round_ in range(7):
        if round_==6:active[:]=True
        x,iterations,primal,dual=quadratic(Q,C[active],b[active],tolerance,maximum_iterations,state,keys[active]);total+=iterations
        violation=np.maximum(b-C@x,0);missing=(violation>tolerance)&~active
        if not missing.any() or active.all():
            state.update(workingSetRounds=round_+1,activeConstraints=int(active.sum()),fullConstraints=len(b),retainedViolation=float(violation.max(initial=0)))
            return x,total,max(primal,float(violation.max(initial=0))),dual
        active|=missing


def quadratic(Q,C,b,tolerance,maximum_iterations,state=None,row_keys=None):
    state={} if state is None else state;rho=float(state.get('rho',2.));ctc=C.T@C;solve=factorized((Q+rho*ctc).tocsc());x=state.get('x',np.zeros(Q.shape[0])).copy()
    if len(x)!=Q.shape[0]:x=np.zeros(Q.shape[0])
    keys=np.arange(len(b)) if row_keys is None else np.asarray(row_keys);u=np.zeros(len(b))
    if 'keys' in state:
        _,a,c=np.intersect1d(keys,state['keys'],return_indices=True);u[a]=state['u'][c]
    z=np.maximum(C@x+u,b);best=x.copy();best_violation=float(np.maximum(b-C@x,0).max(initial=0));best_u=u.copy();best_rho=rho;converged=False
    stationary=[];stalled=False
    for iteration in range(1,maximum_iterations+1):
        x=solve(rho*(C.T@(z-u)));ax=C@x;old=z
        relaxed=1.6*ax-.6*old;z=np.maximum(relaxed+u,b);u+=relaxed-z
        primal=float(abs(ax-z).max(initial=0));dual=float(abs(rho*(C.T@(z-old))).max(initial=0));violation=float(np.maximum(b-ax,0).max(initial=0))
        if violation<best_violation or (violation<=tolerance and float(x@(Q@x))<float(best@(Q@best))):best=x.copy();best_u=u.copy();best_rho=rho;best_violation=violation
        if primal<tolerance and dual<tolerance:best=x.copy();best_u=u.copy();best_rho=rho;best_violation=violation;converged=True;break
        stationary.append(violation)
        if len(stationary)>200:stationary.pop(0)
        # Retain progress and report a bounded failure when the dual has
        # settled but a primal conflict is stationary. Never mark this as
        # feasible; final geometric gates still decide whether to retain it.
        if iteration>=300 and dual<tolerance*.1 and primal>tolerance and max(stationary)-min(stationary)<tolerance*.01:stalled=True;break
        if iteration%100==0:print('zone layers',iteration,'violation',violation,'dual',dual,flush=True)
        if iteration%50==0:
            new=float(np.clip(rho*2 if primal>5*dual else rho/2 if dual>5*primal else rho,1/1024,1024))
            if new!=rho:u*=rho/new;rho=new;solve=factorized((Q+rho*ctc).tocsc())
    if not np.isfinite(best).all():raise ValueError('Nonfinite layer quadratic')
    if best_violation>max(1e-9,tolerance*.001):
        polished,projection=feasible_polish(Q,C,b,best)
        if projection['applied']:
            best=polished;best_violation=float(np.maximum(b-C@best,0).max(initial=0));primal=best_violation;converged=False
        state['feasibilityProjection']=projection
    state.update(x=best.copy(),u=best_u,keys=keys.copy(),rho=best_rho,converged=converged,stalled=stalled,retainedViolation=best_violation)
    return best,iteration,primal,dual
