"""Geometry operations shared by garment analysis, refit and post-processing.

All positions and length parameters use millimetres. No outfit identifiers,
material indices, body slots or filesystem paths belong in this module.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from reference_surface import areas
from mesh_crossings import crossing_pairs


def operator(v, t):
    double=2*areas(v[t]); rows=[]; cols=[]; values=[]; mass=np.zeros(len(v))
    for k in range(3):
        a=(k+1)%3; b=(k+2)%3
        cot=np.clip(np.sum((v[t[:,a]]-v[t[:,k]])*(v[t[:,b]]-v[t[:,k]]),axis=1)/np.maximum(double,1e-12),0,100)*.5
        rows.extend([t[:,a],t[:,b]]); cols.extend([t[:,b],t[:,a]]); values.extend([cot,cot]); np.add.at(mass,t[:,k],double/6)
    adjacency=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(v),len(v))).tocsr()
    return diags(np.asarray(adjacency.sum(1)).ravel())-adjacency,np.maximum(mass,1e-8)


def project_rotation(matrix):
    u,_,vt=np.linalg.svd(matrix);sign=np.ones((len(matrix),3));sign[:,2]=np.linalg.det(u@vt)
    return (u*sign[:,None,:])@vt


def body_rotations(source, target, triangles, radius=18.):
    if source.shape!=target.shape:raise ValueError('Body correspondence requires matching vertex indices')
    edges=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    i,j=edges.T;e=source[j]-source[i];f=target[j]-target[i]
    outer=f[:,:,None]*e[:,None,:]/np.maximum(np.linalg.norm(e,axis=1),1e-5)[:,None,None]
    cov=np.zeros((len(source),3,3));np.add.at(cov,i,outer);np.add.at(cov,j,outer)
    local=project_rotation(cov);L,mass=operator(source,triangles)
    smooth=spsolve((diags(mass)+radius**2*L).tocsc(),mass[:,None]*local.reshape(-1,9))
    return project_rotation(smooth.reshape(-1,3,3))


def curve_fit(source, initial, rotations, curves, fixed):
    """Fit open or closed feature chains with any number of hard UV pins."""
    targets=initial.copy();reports=[];ids=[]
    for record in curves:
        curve=np.asarray(record['vertices'],int);closed=record['closed'];n=len(curve)
        ids.extend(curve)
        if n<3:continue
        v=source[curve];q=initial[curve];segments=np.c_[np.arange(n-1),np.arange(1,n)]
        if closed:segments=np.vstack([segments,[n-1,0]])
        length=np.maximum(np.linalg.norm(v[segments[:,1]]-v[segments[:,0]],axis=1),1e-9)
        D=coo_matrix((np.c_[-1/length,1/length].ravel(),(np.repeat(np.arange(len(segments)),2),segments.ravel())),shape=(len(segments),n)).tocsr()
        centre=np.arange(n) if closed else np.arange(1,n-1)
        prev=(centre-1)%n;nxt=(centre+1)%n
        before=np.linalg.norm(v[centre]-v[prev],axis=1);after=np.linalg.norm(v[nxt]-v[centre],axis=1)
        arc=np.maximum((before+after)/2,1e-9);before=np.maximum(before,1e-9);after=np.maximum(after,1e-9)
        K=coo_matrix((np.c_[1/(arc*before),-(1/before+1/after)/arc,1/(arc*after)].ravel(),(np.repeat(np.arange(len(centre)),3),np.c_[prev,centre,nxt].ravel())),shape=(len(centre),n)).tocsr()
        vertexmass=np.zeros(n);np.add.at(vertexmass,segments[:,0],length/2);np.add.at(vertexmass,segments[:,1],length/2)
        scale=float(np.median(np.linalg.norm(q[segments[:,1]]-q[segments[:,0]],axis=1)/length))
        curvature=scale*np.einsum('nij,nj->ni',rotations[curve[centre]],K@v)
        segmentR=project_rotation((rotations[curve[segments[:,0]]]+rotations[curve[segments[:,1]]])/2)
        tangent=scale*np.einsum('nij,nj->ni',segmentR,D@v)
        Q=100*(K.T@diags(arc)@K)+.1*(D.T@diags(length)@D)+diags(.0025*vertexmass)
        rhs=100*K.T@(arc[:,None]*curvature)+.1*D.T@(length[:,None]*tangent)+.0025*vertexmass[:,None]*q
        pin=fixed[curve].copy()
        if not closed:pin[[0,-1]]=True
        known=np.flatnonzero(pin);free=np.flatnonzero(~pin);proposed=q.copy()
        if len(free):proposed[free]=spsolve(Q[free][:,free].tocsc(),rhs[free]-Q[free][:,known]@q[known])
        # Branch endpoints are fixed; feature chains can share these safely.
        targets[curve]=proposed
        error=lambda x:float(np.sqrt(np.average(np.sum((K@x-curvature)**2,axis=1),weights=arc)))
        reports.append(dict(id=record['id'],vertices=n,closed=closed,uvPins=int(fixed[curve].sum()),before=error(q),proposed=error(proposed)))
    return np.unique(np.asarray(ids,int)),targets,reports


def safe_correction(before,t,correction,max_move=2.):
    maximum=float(np.linalg.norm(correction,axis=1).max());cap=min(1.,max_move/max(maximum,1e-12))
    normal=np.cross(before[t[:,1]]-before[t[:,0]],before[t[:,2]]-before[t[:,0]])
    history=[]
    for alpha in [cap,cap*.5,cap*.25,cap*.125,0.]:
        q=before+alpha*correction;cross=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
        bad=(np.sum(cross*normal,axis=1)<=0)|(np.linalg.norm(cross,axis=1)<1e-9)
        pairs=crossing_pairs(q[t],q[t],self_faces=t) if not bad.any() else []
        history.append(dict(fraction=alpha,reversedOrCollapsed=int(bad.sum()),intersections=len(pairs)))
        if not bad.any() and not len(pairs):return q,history
    raise ValueError('Input geometry is invalid even without correction; review required')


def curvature_system(p,t,q,rotation,radius=12.,fidelity_radius=5.):
    L,mass=operator(p,t);expected=np.einsum('nij,nj->ni',rotation,L@p)
    defect=(L@q-expected)/mass[:,None]
    low=spsolve((diags(mass)+radius**2*L).tocsc(),mass[:,None]*defect)
    excess=defect-low;Q=L.T@diags(1/mass)@L+diags(mass/fidelity_radius**4)
    rhs=-L.T@excess
    return L,mass,expected,low,excess,Q,rhs
