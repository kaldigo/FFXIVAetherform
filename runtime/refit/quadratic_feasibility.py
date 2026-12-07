"""Weighted L1 correction with full-row checks and caller-owned numerical error."""
import numpy as np
import time


def feasible_polish(Q,C,b,x,time_limit=None,feasibility_tolerance=1e-9,maximum_residual=None):
    from scipy.sparse import csr_matrix,eye,hstack,vstack
    from scipy.optimize import linprog
    C=C.tocsr(copy=True);C.eliminate_zeros();active=np.unique(C.indices);n=len(active)
    if not n:
        violation=float(np.maximum(b-C@x,0).max(initial=0))
        if violation>feasibility_tolerance:return x,dict(applied=False,status=2,reason='No mutable correction coordinate can satisfy the rows',maximumViolation=violation)
        return x.copy(),dict(applied=True,status=0,maximumCorrection=0.,rmsCorrection=0.,maximumViolation=violation,originalCorrectionCoordinates=len(x),activeCorrectionCoordinates=0)
    # Coordinates absent from every row have an exactly zero optimal
    # correction. Retain them without adding variables and bounds to the LP.
    started=time.perf_counter();candidate=np.asarray(x,dtype=float).copy();violation=np.maximum(b-C@candidate,0);selected=np.flatnonzero(violation>feasibility_tolerance);bounded_residual=False
    weight=np.sqrt(np.maximum(Q.diagonal(),1e-12));weight/=max(float(np.median(weight)),1e-12)
    for round_number in range(40):
        if not len(selected):
            correction=candidate-x
            return candidate,dict(applied=True,status=0,maximumCorrection=float(abs(correction).max(initial=0)),rmsCorrection=float(np.sqrt(np.mean(correction**2))),maximumViolation=float(violation.max(initial=0)),originalCorrectionCoordinates=len(x),activeCorrectionCoordinates=0,unshiftedEquivalentModel=True,cuttingPlaneRounds=round_number,allOriginalRowsChecked=True)
        rows=C[selected];working=np.unique(rows.indices);count=len(working)
        if not count:return x,dict(applied=False,status=2,reason='A violated row has no mutable coordinate')
        constrained=rows[:,working];I=eye(count,format='csr');zero=csr_matrix(constrained.shape);centre=np.asarray(x)[working]
        A=vstack([hstack([-constrained,zero]),hstack([I,-I]),hstack([-I,-I])],format='csr')
        # Final coordinates avoid cancellation in b-Cx. Rows absent from the
        # working set are checked against the completed candidate every round.
        # Adding violated rows preserves the full weighted L1 objective: all
        # unused coordinates stay exactly at their original optimum x.
        rhs=np.r_[-b[selected],centre,-centre]
        objective=np.r_[np.zeros(count),weight[working]];bounds=[(None,None)]*count+[(0,None)]*count
        if bounded_residual:
            # Keep the original C and b. An explicit residual variable records
            # the caller's already permitted numerical error; it is bounded
            # below that caller's acceptance and every original row is checked.
            residual_column=csr_matrix(np.r_[-np.ones(len(selected)),np.zeros(2*count)][:,None])
            A=hstack([A,residual_column],format='csr');objective=np.r_[objective,0.];bounds.append((0.,max(0.,maximum_residual-2*feasibility_tolerance)))
        options={'presolve':False,'primal_feasibility_tolerance':feasibility_tolerance,'dual_feasibility_tolerance':feasibility_tolerance}
        if time_limit is not None:
            remaining=time_limit-(time.perf_counter()-started)
            if remaining<=0:return x,dict(applied=False,status=1,reason='Feasibility time budget exhausted')
            options['time_limit']=remaining
        result=linprog(objective,A_ub=A,b_ub=rhs,bounds=bounds,method='highs',options=options)
        if not result.success and result.status in (2,4) and maximum_residual is not None and not bounded_residual:
            bounded_residual=True
            continue
        if not result.success:return x,dict(applied=False,status=int(result.status),reason=result.message,cuttingPlaneRounds=round_number+1)
        candidate=np.asarray(x,dtype=float).copy();candidate[working]=result.x[:count]
        allowed=maximum_residual if bounded_residual else feasibility_tolerance
        violation=np.maximum(b-C@candidate,0);bad=np.flatnonzero(violation>allowed+max(1e-12,allowed*1e-8))
        if not len(bad):
            correction=candidate-x
            return candidate,dict(applied=True,status=0,maximumCorrection=float(abs(correction).max(initial=0)),rmsCorrection=float(np.sqrt(np.mean(correction**2))),maximumViolation=float(violation.max(initial=0)),originalCorrectionCoordinates=len(x),activeCorrectionCoordinates=count,unshiftedEquivalentModel=not bounded_residual,unshiftedFinalCoordinates=True,constraintTargetsUnchanged=True,numericalResidualBudget=maximum_residual if bounded_residual else 0.,cuttingPlaneRounds=round_number+1,workingConstraints=len(selected),fullConstraints=len(b),allOriginalRowsChecked=True)
        additional=np.setdiff1d(bad,selected)
        if not len(additional):return x,dict(applied=False,status=4,reason='LP residual exceeds the requested feasibility tolerance',maximumViolation=float(violation.max(initial=0)))
        selected=np.union1d(selected,additional)
    return x,dict(applied=False,status=1,reason='Feasibility working set did not converge')
