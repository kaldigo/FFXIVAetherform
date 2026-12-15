"""Conservative source-layer repair bounded by the measured reconstruction."""
from collections import deque
import numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye,vstack
from garment_geometry import operator
from garment_boundary_spacing import vector_rows


class BoundedRepairStalled(ValueError):
    def __init__(self, diagnostics):
        super().__init__('Bounded repair stalled with clearance above tolerance')
        self.diagnostics = diagnostics


class EarlyClearancePlateau:
    """Track best clearance residual without altering the optimizer's iterates."""

    def __init__(self, tolerance, nominal_iterations):
        self.tolerance = tolerance
        self.first_check = .75 * nominal_iterations
        self.best_primal = float('inf')
        self.samples = deque(maxlen=4)

    def __call__(self, iteration, primal, dual):
        self.best_primal = min(self.best_primal, primal)
        if iteration % 50:
            return None
        self.samples.append((iteration, self.best_primal))
        if (iteration < self.first_check or len(self.samples) < self.samples.maxlen
                or self.best_primal <= 50 * self.tolerance):
            return None

        start_iteration, start_residual = self.samples[0]
        improvement = (start_residual - self.best_primal) / start_residual
        if improvement >= .02:
            return None

        return dict(iteration=iteration, windowStart=start_iteration, bestPrimal=self.best_primal,
                    primal=primal, dual=dual, relativeImprovement=improvement,
                    tolerance=self.tolerance, detector='early clearance plateau')


class BoundedProgress:
    """Watch clearance progress after the solver has started over-relaxing."""

    def __init__(self, tolerance, nominal_iterations):
        self.tolerance = tolerance
        self.nominal_iterations = nominal_iterations
        self.best_primal = float('inf')
        self.samples = deque(maxlen=5)
        self.early = EarlyClearancePlateau(tolerance, nominal_iterations)

    def __call__(self, iteration, primal, dual):
        early_record = self.early(iteration, primal, dual)
        if early_record is not None:
            raise BoundedRepairStalled(early_record)
        self.best_primal = min(self.best_primal, primal)
        if iteration % 100:
            return
        self.samples.append((iteration,self.best_primal))
        if (len(self.samples)<self.samples.maxlen or iteration<self.nominal_iterations+100 or
            self.best_primal<=20*self.tolerance):
            return
        previous_iteration, previous_best = self.samples[0]
        improvement = (previous_best-self.best_primal)/previous_best
        if improvement<.05:
            raise BoundedRepairStalled(dict(iteration=iteration,windowStart=previous_iteration,
                                           bestPrimal=self.best_primal,primal=primal,dual=dual,
                                           relativeImprovement=improvement,tolerance=self.tolerance))


def native_frames(position,triangles):
    """Local source frames rotate with the mesh; unused vertices stay fixed."""
    count=len(position);frames=np.broadcast_to(np.eye(3),(count,3,3)).copy()
    ids,first=np.unique(triangles.ravel(),return_index=True)
    tri=position[triangles[first//3]];x=tri[:,1]-tri[:,0]
    z=np.cross(x,tri[:,2]-tri[:,0]);valid=(np.linalg.norm(x,axis=1)>1e-10)&(np.linalg.norm(z,axis=1)>1e-10)
    x=x[valid]/np.linalg.norm(x[valid],axis=1)[:,None];z=z[valid]/np.linalg.norm(z[valid],axis=1)[:,None]
    frames[ids[valid]]=np.stack((x,np.cross(z,x),z),axis=2)
    return frames


def unsupported_motion(reference,flat,candidate,repaired):
    """Flag repair motion larger than its original supporting native facet."""
    if 'sourcePosition' not in reference or 'sourceFace' not in reference:return np.array([],int)
    original=reference['sourcePosition'][reference['sourceFace']]
    diameter=np.linalg.norm(original-original[:,[1,2,0]],axis=2).max(1)
    support=np.zeros(len(flat));np.maximum.at(support,reference['triangles'].ravel(),np.repeat(diameter,3))
    return np.flatnonzero((support>1e-6)&(np.linalg.norm(repaired-candidate,axis=1)>support))


def constrain(flat,t,candidate,skin,fixed,w,spacing=None,smoothing_mm=3.,cloth_fidelity=8.,tolerance=1e-4,maximum_iterations=1500,*,detect_stall=False):
    """Keep native knots and joins exact without inventing a new source shape.

    Each local coordinate stays between the original and normal-reconstructed
    surfaces. Generated profile samples remain fidelity targets rather than
    independent absolute pins. All physical layer and join rows remain hard.
    """
    from reconstruction_layers import gaps
    from reconstruction_layer_vector import quadratic
    count=len(flat);frames=native_frames(flat,t);local=np.einsum('nji,nj->ni',frames,candidate-flat)
    used=np.zeros(count,bool);used[np.unique(t)]=True
    free=np.repeat(~fixed&used,3)&(abs(local.ravel())>1e-7)
    rows=np.broadcast_to(np.arange(3*count).reshape(count,3,1),(count,3,3));cols=np.broadcast_to(np.arange(3*count).reshape(count,1,3),(count,3,3))
    B=coo_matrix((frames.ravel(),(rows.ravel(),cols.ravel())),shape=(3*count,3*count)).tocsr()[:,free]
    vertices=np.c_[t[w['clothFace']],t[w['skinFace']]];weights=np.c_[w['clothBary'],-w['skinBary']]
    values=weights[:,:,None]*w['normal'][:,None,:];columns=vertices[:,:,None]*3+np.arange(3)
    C=coo_matrix((values.ravel(),(np.repeat(np.arange(len(vertices)),18),columns.ravel())),shape=(len(vertices),3*count)).tocsr()@B
    bound=w['sourceGapMm']-gaps(candidate,t,w)
    if spacing is not None and len(spacing['vertices']):
        A,r=vector_rows(spacing,candidate);A=A@B;C=vstack((C,A,-A),format='csr');bound=np.r_[bound,r-.001,-r-.001]
    I=eye(int(free.sum()),format='csr');C=vstack((C,I,-I),format='csr');bound=np.r_[bound,np.minimum(-local,0).ravel()[free],-np.maximum(-local,0).ravel()[free]]
    authority=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel());active=authority>1e-12
    if np.any(~active&(bound>tolerance)):raise ValueError('Measured source controls contradict the bounded source surface')
    if not free.any():
        return candidate.copy(),dict(method='native-frame-shape-bounded-source-clearance',iterations=0,maximumClearanceDeficitMm=float(np.maximum(bound,0).max(initial=0)))
    C=diags(1/authority[active])@C[active];bound=bound[active]/authority[active]
    if detect_stall:
        from layer_acceleration import infeasible
        if infeasible(C,bound,tolerance):
            raise BoundedRepairStalled(dict(detector="infeasible bounded constraints",iteration=0))
    L,mass=operator(flat,t);sv=np.zeros(count,bool);sv[np.unique(t[skin])]=True
    Q=(B.T@kron(diags(mass*np.where(sv,1.,cloth_fidelity))+smoothing_mm**2*L,eye(3),format='csc')@B).tocsc();Q/=max(float(np.median(Q.diagonal())),1e-6)
    checkpoint=BoundedProgress(tolerance,maximum_iterations) if detect_stall else None
    # The integrated scaffold supplies the orientation, as in the ordinary
    # source-layer solver. Curvature can legitimately rotate its slopes past
    # the original flat facets. Blending toward those facets can itself fold
    # an otherwise valid repair and lose the required physical clearance.
    original=np.cross(candidate[t[:,1]]-candidate[t[:,0]],candidate[t[:,2]]-candidate[t[:,0]]);area=(original*original).sum(1)
    def valid(p):
        cross=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        return bool((np.einsum('ni,ni->n',cross,original)[area>1e-18]>.05*area[area>1e-18]).all())
    # The previous long solve often exhausted its budget before using
    # this same constrained projection. Try it directly from zero correction,
    # with all normalized rows and the same final geometric checks.
    from quadratic_feasibility import feasible_polish
    state={}
    x,projection=feasible_polish(Q,C,bound,np.zeros(Q.shape[0]),time_limit=10.,
                                 feasibility_tolerance=max(1.e-9,min(1.e-7,tolerance*.001)))
    result=candidate+(B@x).reshape(-1,3)
    if projection['applied'] and projection['maximumViolation']<tolerance and valid(result):
        iterations,primal,dual=0,projection['maximumViolation'],None
        state['feasibilityProjection']=projection
    else:
        x,iterations,primal,dual=quadratic(Q,C,bound,tolerance,maximum_iterations,state,checkpoint=checkpoint)
        result=candidate+(B@x).reshape(-1,3)
    fraction=1.
    if not valid(result):raise ValueError('Shape-bounded source reconstruction reverses the integrated scaffold')
    # Validate the actual retained point, including spacing and box bounds.
    correction=np.einsum('nji,nj->ni',frames,result-candidate).ravel()[free]
    violation=float(np.maximum(bound-C@correction,0).max(initial=0))
    if violation>2*tolerance or not valid(result):raise ValueError('Shape-bounded source reconstruction failed geometric validation')
    if np.linalg.norm(result[fixed]-candidate[fixed],axis=1).max(initial=0)>1e-6:raise ValueError('Shape-bounded source reconstruction moved a measured control')
    return result,dict(method='native-frame-shape-bounded-source-clearance',iterations=iterations,primalResidualMm=primal,dualResidual=dual,maximumClearanceDeficitMm=violation,minimumRetainedShapeFraction=fraction,feasibilityProjection=state.get('feasibilityProjection'))
