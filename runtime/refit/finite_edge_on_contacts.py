"""Finite ray witnesses for contacts whose ray lies in the host plane."""
import itertools
import numpy as np
from scipy.linalg import qr
from scipy.sparse import coo_matrix


def witnesses(points,direction,tolerance=1e-8):
    n=direction/np.linalg.norm(direction);helper=np.eye(3)[np.argmin(abs(n))];u=np.cross(n,helper);u/=np.linalg.norm(u);v=np.cross(n,u)
    xy=(points-points.mean((0,1)))@np.stack([u,v],axis=1)
    A=np.r_[np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]],float),np.c_[xy[0].T,-xy[1].T]];b=np.array([1.,1.,0.,0.]);scale=np.maximum(np.linalg.norm(A,axis=1),1e-12);A/=scale[:,None];b/=scale
    _,R,pivot=qr(A.T,pivoting=True,mode='economic');rank=int((abs(R.diagonal())>1e-10).sum());rows=pivot[:rank];used=set();result=[]
    for columns in itertools.combinations(range(6),rank):
        M=A[rows][:,columns]
        if abs(np.linalg.det(M))<1e-12:continue
        values=np.linalg.solve(M,b[rows])
        if values.min(initial=0)<-tolerance or np.max(abs(A[:,columns]@values-b))>tolerance:continue
        weights=np.zeros(6);weights[list(columns)]=np.maximum(values,0);weights[:3]/=weights[:3].sum();weights[3:]/=weights[3:].sum();key=tuple(np.rint(weights*1e8).astype(int))
        if key in used:continue
        used.add(key);result.append((weights,np.asarray(columns,int)))
    return result


def residual_gradient(points,source,axis,coordinates,active,zero_rest=False,source_minimum=None):
    from zone_solve import triangle_frames
    from contact_frame_jacobian import frame_gradient
    n=triangle_frames(points[1:])[0]@coordinates
    sign=np.r_[np.ones(3),-np.ones(3)];flat=(points-points.mean((0,1))).reshape(6,3)
    M=np.zeros((5,len(active)+1));M[0,:-1]=active<3;M[1,:-1]=active>=3;M[2:,:-1]=(flat[active]*sign[active,None]).T;M[2:,-1]=-n
    rhs=np.array([1.,1.,0.,0.,0.]);inverse=np.linalg.pinv(M,rcond=1e-11);x=inverse@rhs
    weights=np.zeros(6);weights[active]=x[:-1];g=float(x[-1]);source_coeff=(source.reshape(6,3)[active]@axis)*sign[active];raw=float(source_coeff@x[:-1]);rest=0. if zero_rest else np.clip(raw,0.,.01) if source_minimum is None else source_minimum
    loss=np.r_[np.zeros(len(active)),1.]
    if source_minimum is None and not zero_rest and 1e-10<raw<.01-1e-10:loss[:-1]-=source_coeff
    adjoint=loss@inverse;vector=adjoint[2:];gradient=-weights[:,None]*sign[:,None]*vector
    gradient[3:]+=g*frame_gradient(points[1][None],vector[None],coordinates[None])[0]
    return g-rest,gradient


def rows(p,q,t,child,host,source,axis,coordinates,raw,valid,source_minimum=None):
    from zone_solve import triangle_frames
    from native_alias_contact import restore_alias_bounds
    points=q[t[[child,host]]];n=triangle_frames(points[1:])[0]@coordinates;found=witnesses(points,n)
    if not found:return None
    weights=np.stack([v[0] for v in found]);vertices=np.tile(np.r_[t[child],t[host]],(len(found),1));sign=np.r_[np.ones(3),-np.ones(3)]
    coefficients=weights[:,:,None]*sign[None,:,None]*n
    F=coo_matrix((coefficients.ravel(),(np.repeat(np.arange(len(found)),18),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(found),3*len(p))).tocsr()
    rest=np.clip((weights[:,:3]@source[0]-weights[:,3:]@source[1])@axis,0.,.01) if source_minimum is None else np.full(len(found),source_minimum)
    (_,rest),changed=restore_alias_bounds((F,rest),raw,valid);zero=np.zeros(len(rest),bool)
    for _,_,row,_ in changed:zero[row]=True
    values=[];gradients=[]
    for index,(_,active) in enumerate(found):
        value,gradient=residual_gradient(points,source,axis,coordinates,active,zero[index],source_minimum);values.append(value);gradients.append(gradient)
    J=coo_matrix((np.asarray(gradients).ravel(),(np.repeat(np.arange(len(found)),18),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=F.shape).tocsr()
    return J,J@q.ravel()-np.asarray(values)
