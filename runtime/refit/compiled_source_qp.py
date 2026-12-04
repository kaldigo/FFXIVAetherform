"""Compiled source QP with the reconstruction's existing feasibility precision."""
import sys,time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent/'solver-libraries'))
import numpy as np
import osqp
from scipy.sparse import triu
EVENTS=[]
_destination=None
class FastQPFailure(ValueError):pass
def save_events():
    if _destination is not None:
        import json
        (_destination/'events.json').write_text(json.dumps(EVENTS,indent=2))
def fast_solve(Q,C,b,tolerance,maximum_iterations,state=None,row_keys=None):
    state={} if state is None else state;state.pop('feasibilityProjection',None);keys=np.arange(len(b)) if row_keys is None else np.asarray(row_keys)
    if not len(b) or np.max(b)<=0:return np.zeros(Q.shape[0]),0,0.,0.
    start=time.perf_counter();solver=osqp.OSQP(algebra='builtin')
    solver.setup(P=triu(Q,format='csc'),q=np.zeros(Q.shape[0]),A=C.tocsc(),l=b,u=np.full(len(b),np.inf),verbose=False,eps_abs=tolerance*.1,eps_rel=0.,eps_prim_inf=1e-9,eps_dual_inf=1e-9,max_iter=max(10000,maximum_iterations),polishing=True,adaptive_rho_interval=50,time_limit=10.)
    if '_sourceX' in state and len(state['_sourceX'])==Q.shape[0]:
        y=np.zeros(len(b));_,a,c=np.intersect1d(keys,state['_sourceKeys'],return_indices=True);y[a]=state['_sourceY'][c];solver.warm_start(x=state['_sourceX'],y=y)
    answer=solver.solve(raise_error=False);status=int(answer.info.status_val);usable=status in (1,2,7,8) and answer.x is not None and np.isfinite(answer.x).all();x=answer.x if usable else np.zeros(Q.shape[0])
    violation=float(np.maximum(b-C@x,0).max(initial=0));event=dict(status=answer.info.status,variables=Q.shape[0],rows=len(b),iterations=int(answer.info.iter),compiledSeconds=time.perf_counter()-start,initialViolationMm=violation);EVENTS.append(event)
    if not usable or violation>max(1e-9,tolerance*.001):
        from quadratic_feasibility import feasible_polish
        precision=max(1e-9,min(1e-7,tolerance*.001));x,projection=feasible_polish(Q,C,b,x,time_limit=15.,feasibility_tolerance=precision);projection['feasibilityTolerance']=precision;state['feasibilityProjection']=projection;event['feasibilityProjection']=projection
        if not projection['applied']:event['seconds']=time.perf_counter()-start;save_events();raise FastQPFailure('Compiled source QP has no verified feasible iterate')
        violation=float(np.maximum(b-C@x,0).max(initial=0))
    event.update(seconds=time.perf_counter()-start,finalViolationMm=violation)
    save_events()
    if not np.isfinite(x).all() or violation>=tolerance:raise FastQPFailure('Compiled source QP exceeds unchanged reconstruction tolerance')
    state.update(_sourceX=x.copy(),_sourceY=answer.y.copy() if usable else np.zeros(len(b)),_sourceKeys=keys.copy())
    return x,int(answer.info.iter),violation,float(answer.info.dual_res)

def install(destination):
    """Accelerate the identical source problems; retain their numeric backend."""
    import inspect
    import reconstruction_layers as scalar
    import reconstruction_layer_vector as vector
    global _destination
    _destination=Path(destination);_destination.mkdir(parents=True,exist_ok=True)
    legacy_scalar=scalar.constrain;legacy_vector=vector.quadratic
    def checked_fast(*args,**kwargs):
        try:return fast_solve(*args,**kwargs)
        except FastQPFailure:raise
        except Exception as error:raise FastQPFailure('Compiled source backend error: '+str(error)) from error
    source=inspect.getsource(legacy_scalar)
    start=source.index('    Q=Q/scale;rho=2.')
    end=source.index('    correction=np.zeros(count);correction[free]=x',start)
    source=source[:start]+"    Q=Q/scale\n    x,iteration,primal,dual_error=compiled_source_quadratic(Q,C,deficit,tolerance,maximum_iterations)\n"+source[end:]
    source=source.replace('def constrain(','def _compiled_scalar_constrain(',1)
    scalar.compiled_source_quadratic=checked_fast
    exec(compile(source,'compiled-source-scalar','exec'),scalar.__dict__)
    def scalar_constrain(*args,**kwargs):
        try:return scalar._compiled_scalar_constrain(*args,**kwargs)
        except FastQPFailure as error:
            EVENTS.append(dict(numericBackendRetained='Same current scalar source problem',reason=str(error)));save_events()
            return legacy_scalar(*args,**kwargs)
    def vector_quadratic(*args,**kwargs):
        try:return checked_fast(*args,**kwargs)
        except FastQPFailure as error:
            EVENTS.append(dict(numericBackendRetained='Same current vector source problem',reason=str(error)));save_events()
            return legacy_vector(*args,**kwargs)
    scalar.constrain=scalar_constrain;vector.quadratic=vector_quadratic
