"""Retain very close source boundary spacing without welding or physics joints."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from garment_geometry import operator


def segment_parameters(a,b,c,d):
    u=b-a;v=d-c;w=a-c;aa=np.sum(u*u,1);bb=np.sum(u*v,1);cc=np.sum(v*v,1);dd=np.sum(u*w,1);ee=np.sum(v*w,1);den=aa*cc-bb*bb
    s=(bb*ee-cc*dd)/np.maximum(den,1e-30);r=(aa*ee-bb*dd)/np.maximum(den,1e-30)
    valid=(den>1e-15)&(s>=0)&(s<=1)&(r>=0)&(r<=1)
    ss=np.stack([s,np.zeros(len(a)),np.ones(len(a)),np.clip(-dd/np.maximum(aa,1e-20),0,1),np.clip((bb-dd)/np.maximum(aa,1e-20),0,1)],1)
    rr=np.stack([r,np.clip(ee/np.maximum(cc,1e-20),0,1),np.clip((ee+bb)/np.maximum(cc,1e-20),0,1),np.zeros(len(a)),np.ones(len(a))],1)
    delta=w[:,None]+ss[:,:,None]*u[:,None]-rr[:,:,None]*v[:,None];dist=np.linalg.norm(delta,axis=2);dist[~valid,0]=np.inf;k=dist.argmin(1);i=np.arange(len(a))
    return ss[i,k],rr[i,k],dist[i,k]


def detect(position,triangles,cloth,max_gap_mm=.5,min_gap_mm=.01,face_sheets=None):
    p=position;t=triangles[cloth]
    if not len(t):return dict(vertices=np.empty((0,4),int),weights=np.empty((0,4)),offset=np.empty((0,3)))
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    if face_sheets is None:
        unique,inv,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True);owner=np.repeat(np.arange(len(t)),3)
        order=np.argsort(inv,kind='stable');start=np.r_[0,np.cumsum(count)[:-1]];both=np.flatnonzero(count==2)
        a=owner[order[start[both]]];b=owner[order[start[both]+1]]
        graph=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(len(t),len(t))).tocsr();_,labels=connected_components(graph,directed=False)
    else:labels=np.asarray(face_sheets)[cloth]
    domains=np.c_[np.repeat(labels,3),edges];unique,count=np.unique(domains,axis=0,return_counts=True);border=unique[count==1,1:];border_sheet=unique[count==1,0]
    centres=p[border].mean(1);radius=np.linalg.norm(p[border]-centres[:,None],axis=2).max(1);rows=[];weights=[];offset=[];seen=set()
    for i,(a,b) in enumerate(border):
        ids=np.flatnonzero((np.arange(len(border))>i)&(border_sheet!=border_sheet[i])&(np.linalg.norm(centres-centres[i],axis=1)<=radius+radius[i]+max_gap_mm))
        if not len(ids):continue
        c,d=border[ids].T;u,v,gap=segment_parameters(np.repeat(p[a,None],len(ids),0),np.repeat(p[b,None],len(ids),0),p[c],p[d])
        for j in np.flatnonzero((gap>=min_gap_mm)&(gap<=max_gap_mm)):
            verts=np.array([a,b,c[j],d[j]]);coef=np.array([1-u[j],u[j],v[j]-1,-v[j]]);pa=(1-u[j])*p[a]+u[j]*p[b];pb=(1-v[j])*p[c[j]]+v[j]*p[d[j]]
            key=(int(border_sheet[i]),int(border_sheet[ids[j]]),*np.rint(np.r_[pa,pb]*1000).astype(int))
            if key in seen:continue
            seen.add(key);rows.append(verts);weights.append(coef);offset.append(pa-pb)
    # A strap can terminate on the interior of a larger panel, not its rim.
    # Query each independent cloth surface completely; a nearest-centre list
    # can be filled by the strap's opposing copies and miss that panel.
    from compare_af_bases import closest_surface
    for child in np.unique(labels):
        samples=np.unique(t[labels==child])
        for host in np.unique(labels):
            if host==child:continue
            faces=t[labels==host]
            lo=p[faces].min((0,1));hi=p[faces].max((0,1));distance_to_bounds=np.maximum(np.maximum(lo-p[samples],p[samples]-hi),0)
            ids=samples[np.linalg.norm(distance_to_bounds,axis=1)<=max_gap_mm]
            if not len(ids):continue
            distance,f,bary=closest_surface(p[ids],p[faces])
            for j in np.flatnonzero((distance>=min_gap_mm)&(distance<=max_gap_mm)):
                verts=np.r_[ids[j],faces[f[j]]];coef=np.r_[1.,-bary[j]];delta=coef@p[verts]
                key=('surface',int(ids[j]),int(host),*np.rint((p[ids[j]]-delta)*1000).astype(int))
                if key in seen:continue
                seen.add(key);rows.append(verts);weights.append(coef);offset.append(delta)
    return dict(vertices=np.array(rows,int).reshape(-1,4),weights=np.array(weights).reshape(-1,4),offset=np.array(offset).reshape(-1,3))


def project(rest,triangles,position,contacts,fixed,desired=None,length_mm=20.,tolerance_mm=.002,point_guides=None):
    verts=contacts['vertices'];coef=contacts['weights'];desired=contacts['offset'] if desired is None else desired
    if not len(verts) and (point_guides is None or not len(point_guides[0])):return position.copy(),dict(contacts=0,maximumSpacingErrorMm=0.,maximumMovementMm=0.)
    rows=np.repeat(np.arange(len(verts)),4);A=coo_matrix((coef.ravel(),(rows,verts.ravel())),shape=(len(verts),len(position))).tocsr();free=np.flatnonzero(~fixed);residual=desired-A@position
    Af=A[:,free];immovable=np.asarray(abs(Af).sum(1)).ravel()<1e-12
    if np.linalg.norm(residual[immovable],axis=1).max(initial=0)>tolerance_mm:raise ValueError('Source boundary spacing conflicts with immutable controls')
    if not len(free):return position.copy(),dict(contacts=len(verts),maximumSpacingErrorMm=float(np.linalg.norm(residual,axis=1).max(initial=0)),maximumMovementMm=0.)
    L,mass=operator(rest,triangles);L=diags(1/np.maximum(L.diagonal(),1e-12))@L
    edges=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);length=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1);scale=max(float(np.median(length[length>1e-8])),1e-6)
    Q=diags(np.ones(len(rest)))+(length_mm/scale)**4*(L.T@L);penalty=1e8
    guide_diagonal=np.zeros(len(position));guide_rhs=np.zeros_like(position)
    if point_guides is not None:
        ids,target=point_guides;np.add.at(guide_diagonal,ids,1000.);np.add.at(guide_rhs,ids,1000.*(target-position[ids]))
    delta=np.zeros_like(position);delta[free]=spsolve((Q[free][:,free]+penalty*(Af.T@Af)+diags(guide_diagonal[free])).tocsc(),penalty*(Af.T@residual)+guide_rhs[free])
    result=position+delta;error=np.linalg.norm(A@result-desired,axis=1)
    if not np.isfinite(result).all() or error.max(initial=0)>tolerance_mm:raise ValueError('Source boundary spacing could not be retained')
    return result,dict(contacts=len(verts),skinContactGuides=0 if point_guides is None else len(point_guides[0]),maximumSpacingErrorMm=float(error.max(initial=0)),maximumMovementMm=float(np.linalg.norm(delta,axis=1).max(initial=0)),policy='Preserve source sheet spacing and skin-relative offsets; no topology weld or movement attachment')


def height_rows(contacts,position,directions):
    v,w=contacts['vertices'],contacts['weights'];n=len(v);row=np.repeat(np.arange(3*n),4);col=np.repeat(v[:,None,:],3,axis=1).ravel()
    value=(w[:,:,None]*directions[v]).transpose(0,2,1).ravel();C=coo_matrix((value,(row,col)),shape=(3*n,len(position))).tocsr()
    residual=(contacts['offset']-np.einsum('ni,nij->nj',w,position[v])).reshape(-1)
    return C,residual


def vector_rows(contacts,position):
    v,w=contacts['vertices'],contacts['weights'];n=len(v);row=np.repeat(np.arange(3*n),4);col=(v[:,None,:]*3+np.arange(3)[None,:,None]).ravel()
    C=coo_matrix((np.repeat(w[:,None,:],3,axis=1).ravel(),(row,col)),shape=(3*n,3*len(position))).tocsr()
    residual=(contacts['offset']-np.einsum('ni,nij->nj',w,position[v])).reshape(-1)
    return C,residual
