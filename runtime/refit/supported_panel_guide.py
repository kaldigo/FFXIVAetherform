"""Extend support residuals on source panels; no interior body attraction."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from reference_surface import areas


def shell_operator(points,triangles):
    p=points[triangles];area=areas(p);cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);normal=cross/(2*area[:,None])
    if np.any(area<1e-10):raise ValueError('Collapsed source panel face')
    grad=np.stack([np.cross(normal,p[:,(i+2)%3]-p[:,(i+1)%3])/(2*area[:,None]) for i in range(3)],1)
    local=np.einsum('nik,njk->nij',grad,grad)*area[:,None,None]
    rows=np.repeat(triangles,3,axis=1).ravel();cols=np.tile(triangles,(1,3)).ravel();n=len(points)
    K=coo_matrix((local.ravel(),(rows,cols)),shape=(n,n)).tocsr();mass=np.bincount(triangles.ravel(),np.repeat(area/3,3),minlength=n)
    return K,mass


def proper_fit(source,target,weight):
    weight=weight/weight.sum();a=weight@source;b=weight@target;extent=np.sqrt(np.maximum(np.linalg.eigvalsh((source-a).T@(weight[:,None]*(source-a))),0))[::-1]
    if len(source)<3 or extent[1]<1.5:raise ValueError('Support footprint lacks a qualified second direction')
    cov=(source-a).T@(weight[:,None]*(target-b));u,s,vt=np.linalg.svd(cov);R=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
    return R,b-R@a,dict(singularValues=s.tolist(),sourceRmsExtentMm=extent.tolist(),rotationDegrees=float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))))


def guide(source,triangles,current,domain_faces,fixed_vertices,bending_length_mm=25.,orientation_rotation=None):
    active=np.unique(triangles[domain_faces]);remap=np.full(len(source),-1,int);remap[active]=np.arange(len(active));t=remap[triangles[domain_faces]];p=source[active];q=current[active];fixed=fixed_vertices[active]
    K,mass=shell_operator(p,t);graph=K.copy();graph.data=np.ones_like(graph.data);_,labels=connected_components(graph,directed=False)
    for label in np.unique(labels):
        if not fixed[labels==label].any():raise ValueError('Supported component has no fixed support')
    R,translation,frame=proper_fit(p[fixed],q[fixed],mass[fixed])
    frame['orientationPolicy']='proper fitted support footprint'
    if orientation_rotation is not None:
        R=np.asarray(orientation_rotation,float)
        if not np.allclose(R.T@R,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(R),1.,atol=1e-10):raise ValueError('Source-pose orientation must be a proper rotation')
        weight=mass[fixed]/mass[fixed].sum();translation=weight@(q[fixed]-p[fixed]@R.T);frame['orientationPolicy']='explicit source-to-target bind-pose orientation'
    frame['guideRotationDegrees']=float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))
    base=p@R.T+translation
    # Same source-relative K + length^2 K M^-1 K guide as the earlier
    # target-guides prototype. Interior panel vertices have no body data term.
    H=K+bending_length_mm**2*(K@diags(1/mass)@K);known=np.flatnonzero(fixed);free=np.flatnonzero(~fixed);residual=np.zeros_like(p);residual[known]=q[known]-base[known]
    if len(free):residual[free]=spsolve(H[free][:,free].tocsc(),-H[free][:,known]@residual[known])
    result=current.copy();result[active]=base+residual;result[fixed_vertices]=current[fixed_vertices]
    frame.update(supportVertices=len(known),freeVertices=len(free),activeVertices=len(active),components=int(labels.max()+1),bendingLengthMm=bending_length_mm,freeEquationResidualMaximum=float(abs((H@residual)[free]).max()) if len(free) else 0.)
    return result,dict(frame=frame,activeVertex=active,rigidRotation=R,rigidTranslation=translation)
