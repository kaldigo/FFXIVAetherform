"""Diagnostic compiled QP backend for the unchanged layer objective and bounds."""
import sys,time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent/'solver-libraries'))
import numpy as np
from scipy.sparse import triu
import osqp

EVENTS=[]

def solve(Q,C,b,tolerance,maximum_iterations,state=None,row_keys=None):
    state={} if state is None else state;keys=np.arange(len(b)) if row_keys is None else np.asarray(row_keys)
    if not len(b) or np.max(b)<=0:
        state.update(converged=True,retainedViolation=0.,workingSetRounds=0,activeConstraints=0,fullConstraints=len(b));return np.zeros(Q.shape[0]),0,0.,0.
    start=time.perf_counter();solver=osqp.OSQP(algebra='builtin')
    solver.setup(P=triu(Q,format='csc'),q=np.zeros(Q.shape[0]),A=C.tocsc(),l=b,u=np.full(len(b),np.inf),verbose=False,eps_abs=tolerance*.1,eps_rel=0.,eps_prim_inf=1e-9,eps_dual_inf=1e-9,max_iter=max(10000,maximum_iterations),polishing=True,adaptive_rho_interval=50,time_limit=10.)
    previous=state.get('_compiledX')
    if previous is not None and len(previous)==Q.shape[0]:
        y=np.zeros(len(b));_,a,c=np.intersect1d(keys,state['_compiledKeys'],return_indices=True);y[a]=state['_compiledY'][c];solver.warm_start(x=previous,y=y)
    result=solver.solve(raise_error=False);status=int(result.info.status_val);x=result.x
    usable=status in (1,2,7,8) and x is not None and np.isfinite(x).all();violation=float(np.maximum(b-C@x,0).max(initial=0)) if usable else float('inf')
    event=dict(status=result.info.status,seconds=time.perf_counter()-start,variables=Q.shape[0],rows=len(b),iterations=int(result.info.iter),maximumViolationMm=violation);EVENTS.append(event)
    if not usable or violation>tolerance:
        # The nonlinear continuation path retries a smaller valid morph step.
        # An infeasibility certificate is never treated as mesh coordinates.
        raise ValueError('Contact solve requests smaller morph step: '+result.info.status)
    # Preserve the existing exact feasibility polish when the compiled solver's
    # own polish leaves a measurable inequality residual.
    if violation>max(1e-9,tolerance*.001):
        from quadratic_feasibility import feasible_polish
        polished,projection=feasible_polish(Q,C,b,x)
        if projection['applied']:x=polished;violation=float(np.maximum(b-C@x,0).max(initial=0))
        state['feasibilityProjection']=projection;event['feasibilityProjection']=projection
    state.update(converged=status in (1,2),retainedViolation=violation,workingSetRounds=1,activeConstraints=len(b),fullConstraints=len(b),_compiledX=x.copy(),_compiledY=result.y.copy(),_compiledKeys=keys.copy())
    return x,int(result.info.iter),max(violation,float(result.info.prim_res)),float(result.info.dual_res)
