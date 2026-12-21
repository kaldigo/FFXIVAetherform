"""Retain very close source boundary spacing without welding or physics joints."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from garment_geometry import operator


def rotated_offsets(rest,contacts,rotations,fixed=None,target=None):
    """Coherent contact frames with the local deformation of exact body anchors.

    One rigid frame preserves unconstrained families. Where a family spans
    several exact body controls, extend their displacement through its contact
    graph before evaluating the rows. A curved body must not be forced back
    into a rigid outline by redundant point/edge spacing constraints.
    """
    from garment_geometry import project_rotation
    v=contacts['vertices'];w=contacts['weights']
    if not len(v):return np.empty((0,3))
    active=np.abs(w)>1e-12;edges=[]
    for vertices,used in zip(v,active):
        ids=vertices[used]
        ids=np.unique(ids)
        edges.extend((int(a),int(b)) for j,a in enumerate(ids) for b in ids[j+1:])
    edges=np.unique(np.sort(np.asarray(edges,int).reshape(-1,2),axis=1),axis=0)
    graph=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(rest),len(rest))).tocsr()
    _,labels=connected_components(graph,directed=False);desired=np.empty((len(v),3))
    owners=labels[v[np.arange(len(v)),active.argmax(1)]]
    for label in np.unique(owners):
        rows=owners==label;ids=np.unique(v[rows][active[rows]])
        frame=project_rotation(rotations[ids].mean(0)[None])[0]
        known=np.flatnonzero(fixed[ids]) if fixed is not None else np.empty(0,int)
        if len(known)<2:
            desired[rows]=np.einsum('ni,nij->nj',w[rows],rest[v[rows]])@frame.T
            continue
        if target is None:raise ValueError('Exact contact controls require target positions')
        lookup=np.full(len(rest),-1,int);lookup[ids]=np.arange(len(ids));base=rest[ids]@frame.T;delta=np.zeros_like(base)
        delta[known]=target[ids[known]]-base[known];free=np.flatnonzero(~fixed[ids])
        if len(free):
            family=edges[labels[edges[:,0]]==label];local=lookup[family]
            length=np.linalg.norm(rest[family[:,0]]-rest[family[:,1]],axis=1)
            # The floor is the source positional precision, not a weld.
            weight=1/np.maximum(length,.001)**2
            G=coo_matrix((np.r_[weight,weight],(np.r_[local[:,0],local[:,1]],np.r_[local[:,1],local[:,0]])),shape=(len(ids),len(ids))).tocsr()
            L=diags(np.asarray(G.sum(1)).ravel())-G
            delta[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,known]@delta[known])
        ideal=base+delta
        desired[rows]=np.einsum('ni,nij->nj',w[rows],ideal[lookup[v[rows]]])
    return desired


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
    from scipy.spatial import cKDTree
    border_tree=cKDTree(centres);maximum_radius=radius.max(initial=0.)
    for i,(a,b) in enumerate(border):
        # Conservative search only; the original exact distance filter and
        # ascending edge order still determine every contact and its identity.
        near=np.asarray(border_tree.query_ball_point(centres[i],radius[i]+maximum_radius+max_gap_mm+1e-10,return_sorted=True),int)
        ids=near[(near>i)&(border_sheet[near]!=border_sheet[i])&(np.linalg.norm(centres[near]-centres[i],axis=1)<=radius[near]+radius[i]+max_gap_mm)]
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
    sheets=np.unique(labels);parts={label:t[labels==label] for label in sheets};points={label:np.unique(parts[label]) for label in sheets}
    bounds={label:(p[faces].min((0,1)),p[faces].max((0,1))) for label,faces in parts.items()};surface_cache={}
    for child in sheets:
        samples=points[child]
        for host in sheets:
            if host==child:continue
            faces=parts[host];lo,hi=bounds[host];distance_to_bounds=np.maximum(np.maximum(lo-p[samples],p[samples]-hi),0)
            ids=samples[np.linalg.norm(distance_to_bounds,axis=1)<=max_gap_mm]
            if not len(ids):continue
            if host not in surface_cache:
                # Projection onto a host is independent of which child owns
                # the query vertex. Build its surface search once and reuse
                # exact vertex results across overlapping child domains.
                queries=np.unique(t[labels!=host]);d=np.maximum(np.maximum(lo-p[queries],p[queries]-hi),0);queries=queries[np.linalg.norm(d,axis=1)<=max_gap_mm]
                distance,f,bary=closest_surface(p[queries],p[faces]);surface_cache[host]=(queries,distance,f,bary)
            queries,distance,f,bary=surface_cache[host];indices=np.searchsorted(queries,ids);distance=distance[indices];f=f[indices];bary=bary[indices]
            for j in np.flatnonzero((distance>=min_gap_mm)&(distance<=max_gap_mm)):
                verts=np.r_[ids[j],faces[f[j]]];coef=np.r_[1.,-bary[j]];delta=coef@p[verts]
                key=('surface',int(ids[j]),int(host),*np.rint((p[ids[j]]-delta)*1000).astype(int))
                if key in seen:continue
                seen.add(key);rows.append(verts);weights.append(coef);offset.append(delta)
    return dict(vertices=np.array(rows,int).reshape(-1,4),weights=np.array(weights).reshape(-1,4),offset=np.array(offset).reshape(-1,3))


def project(rest,triangles,position,contacts,fixed,desired=None,length_mm=20.,tolerance_mm=.002,point_guides=None, *, shared=None):
    verts=contacts['vertices'];coef=contacts['weights'];desired=contacts['offset'] if desired is None else desired
    if shared is None and not len(verts) and (point_guides is None or not len(point_guides[0])):return position.copy(),dict(contacts=0,maximumSpacingErrorMm=0.,maximumMovementMm=0.)
    rows=np.repeat(np.arange(len(verts)),4);A=coo_matrix((coef.ravel(),(rows,verts.ravel())),shape=(len(verts),len(position))).tocsr();free=np.flatnonzero(~fixed);residual=desired-A@position
    Af=A[:,free];immovable=np.asarray(abs(Af).sum(1)).ravel()<1e-12
    if np.linalg.norm(residual[immovable],axis=1).max(initial=0)>tolerance_mm:raise ValueError('Source boundary spacing conflicts with immutable controls')
    if not len(free):return position.copy(),dict(contacts=len(verts),maximumSpacingErrorMm=float(np.linalg.norm(residual,axis=1).max(initial=0)),maximumMovementMm=0.)
    L,mass=operator(rest,triangles);L=diags(1/np.maximum(L.diagonal(),1e-12))@L
    edges=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);length=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1);scale=max(float(np.median(length[length>1e-8])),1e-6)
    Q=diags(np.ones(len(rest)))+(length_mm/scale)**4*(L.T@L);penalty=1e8
    guide_diagonal=np.zeros(len(position));guide_rhs=np.zeros_like(position)
    if shared is not None:
        coupling,guide_rhs = shared.projection(position)
        Q = Q + coupling
    if point_guides is not None:
        ids,target=point_guides;np.add.at(guide_diagonal,ids,1000.);np.add.at(guide_rhs,ids,1000.*(target-position[ids]))
    delta=np.zeros_like(position);delta[free]=spsolve((Q[free][:,free]+penalty*(Af.T@Af)+diags(guide_diagonal[free])).tocsc(),penalty*(Af.T@residual)+guide_rhs[free])
    result=position+delta;error=np.linalg.norm(A@result-desired,axis=1);projection_movement=0.
    if np.isfinite(result).all() and error.max(initial=0)>tolerance_mm:
        # Nearly redundant endpoint/barycentric rows make the large-penalty
        # normal equations ill-conditioned. Finish in constraint space using
        # a rank-revealing solve, without changing any immutable control.
        from scipy.linalg import lstsq
        active=np.flatnonzero(np.asarray(abs(Af).sum(0)).ravel()>1e-12)
        correction=lstsq(Af[:,active].toarray(),desired-A@result,cond=1e-12,lapack_driver='gelsy')[0]
        projection_movement=float(np.linalg.norm(correction,axis=1).max(initial=0))
        result[free[active]]+=correction
        error=np.linalg.norm(A@result-desired,axis=1)
    if not np.isfinite(result).all() or error.max(initial=0)>tolerance_mm:raise ValueError('Source boundary spacing could not be retained')
    return result,dict(contacts=len(verts),skinContactGuides=0 if point_guides is None else len(point_guides[0]),maximumSpacingErrorMm=float(error.max(initial=0)),maximumMovementMm=float(np.linalg.norm(result-position,axis=1).max(initial=0)),constraintProjectionMaximumMm=projection_movement,policy='Preserve source sheet spacing and skin-relative offsets; no topology weld or movement attachment')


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
