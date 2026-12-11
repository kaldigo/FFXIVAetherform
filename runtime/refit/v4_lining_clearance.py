"""Protect the source gap at supported V4 lining joins before layer repair."""
import numpy as np
from scipy.sparse import coo_matrix, eye, kron
from scipy.sparse.linalg import spsolve

from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric
from reconstruction_layers import samples
from reference_surface import boundary_edges
from v4_shared_drape import find_pairs


def position_at(p,t,f,b):
    return np.einsum('ni,nij->nj',b,p[t[f]])


def build_witnesses(flat,t,parents,native,analysis):
    zones=np.full(len(native),-1)
    for zone in analysis['zones']:
        zones[zone['sourceFaces']]=zone['id']
    zone=zones[parents]
    geometry=flat[t]
    n=geometric(flat,t)
    blocks=[]
    groups=find_pairs(native,analysis)
    for group in groups:
        outside=np.flatnonzero(np.isin(zone,group['host_zones']))
        inside=np.flatnonzero(np.isin(zone,group['follower_zones']))
        for src,dst,forward in ((outside,inside,True),(inside,outside,False)):
            if not len(src) or not len(dst):
                continue
            f,b=samples(t[src]);f=src[f]
            q=position_at(flat,t,f,b)
            distance,hit,bc=closest_surface(q,geometry[dst])
            h=dst[hit]
            of,ob,lf,lb=(f,b,h,bc) if forward else (h,bc,f,b)
            delta=position_at(flat,t,of,ob)-position_at(flat,t,lf,lb)
            g=np.einsum('ij,ij->i',delta,n[of])
            opposed=np.einsum('ij,ij->i',n[of],n[lf])<-.7
            good=(distance<=3.)&opposed&(g>=-.025)&(np.linalg.norm(delta-g[:,None]*n[of],axis=1)<=.20)
            supports=[z['support']['points'] for z in analysis['zones'] if z['id'] in group['follower_zones']
                      and z.get('support',{}).get('points')]
            if not supports:
                continue
            support_height=float(np.median(np.concatenate(supports)[:,1]))
            local_tri=geometry[inside]
            length=np.linalg.norm(local_tri-np.roll(local_tri,1,axis=1),axis=2)
            sheet_edge=float(np.median(length[length>1.e-7]))
            source_height=position_at(flat,t,lf,lb)[:,1]
            influence=np.clip((6.*sheet_edge-abs(source_height-support_height))/(4.*sheet_edge),0.,1.)
            influence=influence**2*(3.-2.*influence)
            good&=influence>0.
            blocks.append((of[good],ob[good],lf[good],lb[good],n[of[good]],g[good],influence[good]))
    if not blocks:
        return None,groups
    return tuple(np.concatenate(x) for x in zip(*blocks)),groups


def adjust_lining(p, t, fixed_vertices, spacing, cloth_witnesses):
    if cloth_witnesses is None or not len(cloth_witnesses[0]):
        return p
    of, ob, lf, lb, n, g, influence = cloth_witnesses

    def gap(points):
        difference = position_at(points, t, of, ob) - position_at(points, t, lf, lb)
        return np.einsum("ij,ij->i", difference, n)

    delta0=g-gap(p)
    correction=np.flatnonzero((delta0>.05)&(influence>0.))
    if not len(correction):
        return p
    edges=np.asarray(boundary_edges(t),int)
    locks=np.asarray(fixed_vertices, int)
    if len(edges):
        locks=np.union1d(locks,edges[:,:2])
    if spacing is not None and len(spacing['vertices']):
        locks=np.union1d(locks,spacing['vertices'])
    locks=np.union1d(locks,t[of])
    active=np.setdiff1d(t[lf[correction]],locks)
    if not len(active):
        return p
    address=np.full(len(p),-1,int)
    address[active]=np.arange(len(active))
    vertex=t[lf]
    col=address[vertex]
    rows=np.broadcast_to(np.arange(len(g))[:,None,None],(len(g),3,3))
    cols=3*col[:,:,None]+np.arange(3)
    w=np.broadcast_to((col>=0)[:,:,None],rows.shape)
    coeff=lb[:,:,None]*n[:,None,:]*influence[:,None,None]
    C=coo_matrix((np.broadcast_to(coeff,w.shape)[w],(rows[w],cols[w])),shape=(len(g),3*len(active))).tocsr()
    goal=influence*(-delta0)
    edge=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    selected=(address[edge]>=0).any(axis=1)
    edge=address[edge[selected]]
    cols2=edge.ravel();keep=cols2>=0
    D=coo_matrix((np.tile([1.,-1.],len(edge))[keep],(np.repeat(np.arange(len(edge)),2)[keep],cols2[keep])),
                  shape=(len(edge),len(active))).tocsr()
    regular=kron(eye(len(active))+.65*(D.T@D),eye(3),format='csr')
    move=np.zeros(3*len(active))
    usable=np.diff(C.indptr)>0
    weight=64.
    for _ in range(10):
        select=usable&(C@move>goal)
        J=C[select]
        proposed=spsolve((regular+weight*(J.T@J)).tocsc(),weight*(J.T@goal[select]))
        if np.max(abs(proposed-move))<.0005:
            move=proposed
            break
        move=.4*move+.6*proposed
    incident=np.isin(t,active).any(axis=1)
    a=t[incident]
    cross=lambda v:np.cross(v[a[:,1]]-v[a[:,0]],v[a[:,2]]-v[a[:,0]])
    initial=cross(p)
    area=np.einsum('ij,ij->i',initial,initial)
    q=p.copy()
    alpha=1.
    while alpha>1.e-4:
        q[active]=p[active]+alpha*move.reshape(-1,3)
        if np.all(np.einsum('ij,ij->i',initial,cross(q)) >= .25*area):
            break
        alpha*=.5
    else:
        q=p
    return q
