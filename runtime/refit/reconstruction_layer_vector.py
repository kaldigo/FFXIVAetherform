"""Vector clearance repair when a scalar normal-height correction folds faces."""
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye,vstack
from scipy.sparse.linalg import factorized
from garment_geometry import operator
from reference_surface import unit


def quadratic(Q,C,b,tolerance,maximum_iterations,state=None,row_keys=None,*,checkpoint=None):
    if checkpoint is None and row_keys is not None and not state:
        from layer_acceleration import interior
        answer = interior(Q, C, b, tolerance)
        if answer is not None:
            print("Interior point vector repair", answer[1:], flush=True)
            return answer
    if state is not None:state.pop('feasibilityProjection',None)
    rho=float(state.get('rho',2.)) if state is not None else 2.;ctc=C.T@C;solve=factorized((Q+rho*ctc).tocsc())
    x=state['x'].copy() if state is not None and 'x' in state and len(state['x'])==Q.shape[0] else np.zeros(Q.shape[0])
    u=np.zeros(len(b));keys=np.arange(len(b)) if row_keys is None else np.asarray(row_keys)
    if state is not None and 'keys' in state:
        _,a,c=np.intersect1d(keys,state['keys'],return_indices=True);u[a]=state['u'][c]
    z=np.maximum(C@x+u,b)
    for iteration in range(1,2*maximum_iterations+1):
        x=solve(rho*(C.T@(z-u)));ax=C@x;old=z
        # Preserve every previously converged solution exactly. Only when the
        # original budget is exhausted, continue the same quadratic with
        # over-relaxation; constraints and convergence tolerances stay fixed.
        relaxed=1.6*ax-.6*old if iteration>maximum_iterations else ax
        z=np.maximum(relaxed+u,b);u+=relaxed-z
        primal=float(np.max(abs(ax-z)));dual=float(np.max(abs(rho*(C.T@(z-old)))))
        if iteration%100==0:print('vector layers',iteration,'primal',primal,'dual',dual,flush=True)
        if primal<tolerance and dual<tolerance:
            if state is not None:state.update(x=x.copy(),u=u.copy(),keys=keys.copy(),rho=rho)
            return x,iteration,primal,dual
        if checkpoint is not None:
            checkpoint(iteration,primal,dual)
        if iteration%50==0:
            new=rho*2 if primal>5*dual else rho/2 if dual>5*primal else rho;new=np.clip(new,1/1024,1024)
            if new!=rho:u*=rho/new;rho=new;solve=factorized((Q+rho*ctc).tocsc())
    # Exhausting an iterative budget does not prove these linear rows are
    # infeasible. Try the same feasibility correction used by the final layer
    # operator. The outer solve still checks actual areas, gaps and spacing.
    from quadratic_feasibility import feasible_polish
    # Normalized, nearly dependent source rows can disagree through roundoff.
    # Keep LP precision well inside the existing
    # source tolerance; the unchanged row, area and actual gap checks still
    # decide acceptance. A stricter LP tolerance can falsely report infeasible.
    polish_tolerance=max(1e-9,min(1e-7,tolerance*.001))
    polished,projection=feasible_polish(Q,C,b,x,time_limit=15.,feasibility_tolerance=polish_tolerance)
    projection['feasibilityTolerance']=polish_tolerance
    violation=float(np.maximum(b-C@polished,0).max(initial=0))
    if projection['applied'] and violation<tolerance:
        if state is not None:state.update(x=polished.copy(),u=u.copy(),keys=keys.copy(),rho=rho,feasibilityProjection=projection)
        return polished,iteration,violation,dual
    raise ValueError('Vector clearance did not converge: '+str((primal,dual)))


def constrain(flat,t,candidate,skin,fixed,w,smoothing_mm=3.,cloth_fidelity=8.,tolerance=1e-4,maximum_iterations=6000,directions=None,repair_vertices=None,spacing=None,**unused):
    from reconstruction_layers import gaps
    count=len(candidate);free=np.repeat(~fixed,3);m=len(w['normal'])
    if directions is None:
        B=eye(3*count,format='csr')[:,free]
    else:
        ids=np.flatnonzero(~fixed);repair=np.intersect1d(ids,repair_vertices);d=unit(directions)
        axis=np.eye(3)[np.argmin(abs(d[repair]),axis=1)];u=unit(np.cross(d[repair],axis));v=np.cross(d[repair],u)
        vertices=np.r_[ids,repair,repair];values=np.r_[d[ids],u,v];cols=np.repeat(np.arange(len(vertices)),3);rows=(vertices[:,None]*3+np.arange(3)).ravel()
        B=coo_matrix((values.ravel(),(rows,cols)),shape=(3*count,len(vertices))).tocsr()
    vertex=np.c_[t[w['clothFace']],t[w['skinFace']]];bary=np.c_[w['clothBary'],-w['skinBary']]
    values=bary[:,:,None]*w['normal'][:,None,:];columns=vertex[:,:,None]*3+np.arange(3)
    C=coo_matrix((values.ravel(),(np.repeat(np.arange(m),18),columns.ravel())),shape=(m,3*count)).tocsr()@B
    deficit=w['sourceGapMm']-gaps(candidate,t,w)
    if spacing is not None and len(spacing['vertices']):
        from garment_boundary_spacing import vector_rows
        A,r=vector_rows(spacing,candidate);A=A@B;C=vstack((C,A,-A),format='csr');deficit=np.r_[deficit,r-.001,-r-.001]
    authority=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel());used=authority>1e-12
    if np.any(~used&(deficit>tolerance)):raise ValueError('Vector source clearance conflicts with fixed controls')
    C=diags(1/authority[used])@C[used];b=deficit[used]/authority[used]
    L,mass=operator(flat,t);sv=np.zeros(count,bool);sv[np.unique(t[skin])]=True
    Q=B.T@kron(diags(mass*np.where(sv,1.,cloth_fidelity))+smoothing_mm**2*L,eye(3),format='csc')@B
    Q=Q.tocsc()
    Q=Q/max(float(np.median(Q.diagonal())),1e-6)
    crosses=lambda p:np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    initial=crosses(candidate);n=unit(initial);area=np.linalg.norm(initial,axis=1);active=np.zeros(len(t),bool);delta=np.zeros_like(candidate);iterations=0
    state={};history=[];current=np.zeros(B.shape[1])
    for step in range(48):
        cs=C;bounds=b;keys=np.arange(C.shape[0])
        if active.any():
            ids=np.flatnonzero(active);tv=t[ids];p=candidate+delta;e1=p[tv[:,1]]-p[tv[:,0]];e2=p[tv[:,2]]-p[tv[:,0]]
            g1=np.cross(e2,n[ids]);g2=np.cross(n[ids],e1);gradient=np.stack((-g1-g2,g1,g2),axis=1)
            columns=tv[:,:,None]*3+np.arange(3);A=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(ids)),9),columns.ravel())),shape=(len(ids),3*count)).tocsr()@B
            bound=.15*area[ids]-np.sum(np.cross(e1,e2)*n[ids],axis=1)+np.sum(gradient*delta[tv],axis=(1,2))
            scale=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());valid=scale>1e-12
            if np.any(~valid&(bound>tolerance)):raise ValueError('Vector orientation conflicts with fixed controls')
            A=diags(1/scale[valid])@A[valid];cs=vstack((C,A),format='csr');bounds=np.r_[b,bound[valid]/scale[valid]]
            keys=np.r_[keys,C.shape[0]+ids[valid]]
        x,it,primal,dual=quadratic(Q,cs,bounds,tolerance,maximum_iterations,state,keys);iterations+=it
        proposed=(B@x).reshape(-1,3);full_ratio=np.sum(crosses(candidate+proposed)*n,axis=1)/np.maximum(area,1e-12)
        active|=full_ratio<.2
        # Retain accepted progress. Damping the old point and then taking an
        # unrestricted new step repeatedly invalidated the linearized areas.
        alpha=1.
        for backtrack in range(36):
            accepted=current+alpha*(x-current);trial=(B@accepted).reshape(-1,3)
            ratio=np.sum(crosses(candidate+trial)*n,axis=1)/np.maximum(area,1e-12)
            if np.all(ratio>.05):break
            alpha*=.5
        else:raise ValueError('Vector orientation step could not preserve actual triangle areas')
        current=accepted;delta=trial;result=candidate+delta
        remaining=w['sourceGapMm']-gaps(result,t,w)
        history.append(dict(passNumber=step+1,acceptedFraction=alpha,minimumAreaRatio=float(ratio.min()),maximumClearanceDeficitMm=float(max(0,remaining.max())),iterations=it))
        if 'feasibilityProjection' in state:history[-1]['feasibilityProjection']=state['feasibilityProjection']
        if remaining.max()<=2*tolerance and np.maximum(b-C@current,0).max(initial=0)<=2*tolerance:break
        print('vector orientation refinement',step+1,'faces',int(active.sum()),'step',alpha,'gap',float(remaining.max()),flush=True)
    else:raise ValueError('Vector clearance/orientation did not converge')
    remaining=w['sourceGapMm']-gaps(result,t,w)
    if remaining.max()>2*tolerance:raise ValueError('Vector clearance validation failed')
    if np.maximum(b-C@current,0).max(initial=0)>2*tolerance:raise ValueError('Vector contact spacing validation failed')
    return result,w,dict(method='vector-clearance-with-actual-area-step-control',constraints=m,iterations=iterations,orientationPasses=step+1,orientationConstrainedFaces=int(active.sum()),minimumProjectedAreaRatio=float(ratio.min()),maximumClearanceDeficitMm=float(max(0,remaining.max())),minimumGapMm=float(gaps(result,t,w).min()),primalResidualMm=primal,dualResidual=dual,lineSearchHistory=history,warmStartedQuadraticSolves=True)
