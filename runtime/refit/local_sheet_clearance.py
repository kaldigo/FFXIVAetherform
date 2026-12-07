"""Small source-backed exterior corrections; retain the existing fit elsewhere."""
import numpy as np
from scipy.sparse import coo_matrix,eye,diags,kron
from scipy.sparse.csgraph import dijkstra
from compare_af_bases import closest_surface
from triangle_ray_tree import TriangleRayTree

def carried_positions(before,after,host,bary,children):
    """Keep a carried detail's offset in its parent's moving surface frame."""
    from zone_solve import triangle_frames
    offset=before[children]-np.einsum('ni,nij->nj',bary,before[host])
    rotation=triangle_frames(after[host])@triangle_frames(before[host]).transpose(0,2,1)
    return np.einsum('ni,nij->nj',bary,after[host])+np.einsum('nij,nj->ni',rotation,offset)


def correct(mesh,zones,face_zone,position,samples,fixed=None):
    import osqp
    q=np.asarray(position);p=mesh['nativeFlatPosition'];t=mesh['triangles'];N=len(q)
    fixed=np.zeros(N,bool) if fixed is None else np.asarray(fixed,bool).copy()
    result=q.copy();audits=[]
    roots={}
    for sample in samples:
        zone=int(face_zone[sample['face']]);root=zone
        while zones[root].get('carrier',{}).get('kind')=='applied-carrier':root=int(zones[root]['carrier']['zone'])
        roots.setdefault(root,[]).append(sample)
    for root,local in roots.items():
        family={root};changed=True
        while changed:
            changed=False
            for z in zones:
                c=z.get('carrier',{})
                if c.get('kind')=='applied-carrier' and c.get('zone') in family and z['id'] not in family:family.add(z['id']);changed=True
        master_faces=np.flatnonzero(face_zone==root);master_vertices=np.unique(t[master_faces]);family_faces=np.flatnonzero(np.isin(face_zone,list(family)))
        children=np.setdiff1d(np.unique(t[family_faces]),master_vertices)
        rr=master_vertices.tolist();cc=master_vertices.tolist();vv=np.ones(len(master_vertices)).tolist()
        if len(children):
            _,hit,b=closest_surface(p[children],p[t[master_faces]])
            rr.extend(np.repeat(children,3));cc.extend(t[master_faces[hit]].ravel());vv.extend(b.ravel())
        P=coo_matrix((vv,(rr,cc)),shape=(N,N)).tocsr()
        locked=fixed.copy();locked[np.unique(t[~np.isin(face_zone,list(family))])]=True
        locked_drivers=np.unique(P[locked].indices)
        host_zones={int(face_zone[s['sourceHostFace']]) for s in local};host_faces=np.flatnonzero(np.isin(face_zone,list(host_zones)))
        tree=TriangleRayTree(q[t[host_faces]])
        rows=[];bounds=[];seeds=[]
        for sample in local:
            face=sample['face'];bc=np.asarray(sample['bary']);point=bc@q[t[face]];direction=np.asarray(sample['direction'])
            target=tree.first(point,-direction,minimum=-sample['nativeGridBoundMm'],front_only=False)
            if target is None:continue
            index,distance,bary=target;host=int(host_faces[index]);tri=q[t[host]];normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=np.linalg.norm(normal)
            if normal@direction<=0:continue
            source_host=p[t[sample['sourceHostFace']]];source_normal=np.cross(source_host[1]-source_host[0],source_host[2]-source_host[0]);source_normal/=np.linalg.norm(source_normal)
            source_child=p[t[face]];child_normal=np.cross(source_child[1]-source_child[0],source_child[2]-source_child[0]);child_normal/=np.linalg.norm(child_normal)
            desired=sample['sourceGapMm']*max(0.,float(source_normal@child_normal))
            gap=float(((bary@tri)-point)@normal);deficit=desired-gap
            if deficit<=sample['nativeGridBoundMm']:continue
            field=coo_matrix((bc,([0]*3,t[face])),shape=(1,N)).tocsr()@P
            rows.append(kron(field,coo_matrix((-normal).reshape(1,3)),format='csr'));bounds.append(deficit);seeds.extend(field.indices)
        if not rows:audits.append(dict(root=root,applied=False,reason='No source-backed exterior deficit'));continue
        edges=np.unique(np.sort(np.r_[t[master_faces][:,[0,1]],t[master_faces][:,[1,2]],t[master_faces][:,[2,0]]],axis=1),axis=0)
        lengths=np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1);keep=lengths>1e-8;edges=edges[keep];lengths=lengths[keep]
        G=coo_matrix((np.r_[lengths,lengths],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(N,N)).tocsr()
        native=mesh['sourcePosition'][np.unique(mesh['sourceFace'][master_faces])]
        radius=.5*float(np.median(np.linalg.norm(np.roll(native,-1,axis=1)-native,axis=2).max(1)))
        dist=dijkstra(G,directed=False,indices=np.unique(seeds),min_only=True,limit=radius)
        variables=np.setdiff1d(master_vertices[dist[master_vertices]<radius],locked_drivers)
        columns=(variables[:,None]*3+np.arange(3)).ravel()
        if not len(columns):raise ValueError('Exterior correction has no unprotected variables')
        W=coo_matrix((np.r_[1/lengths**2,1/lengths**2],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(N,N)).tocsr()
        H=eye(N)+radius**2*(diags(np.asarray(W.sum(1)).ravel())-W)
        from scipy.sparse import vstack,triu
        A=vstack(rows,format='csr')[:,columns];bound=np.array(bounds)
        solver=osqp.OSQP(algebra='builtin');solver.setup(P=triu(kron(H[variables][:,variables],eye(3),format='csc'),format='csc'),q=np.zeros(len(columns)),
            A=A.tocsc(),l=bound,u=np.full(len(bound),np.inf),verbose=False,eps_abs=1e-8,eps_rel=0.,max_iter=10000,polishing=True,time_limit=2.)
        solved=solver.solve(raise_error=False)
        if solved.x is None or not np.isfinite(solved.x).all() or np.maximum(bound-A@solved.x,0).max(initial=0)>1e-6:raise ValueError('Local exterior correction did not satisfy original-gap rows')
        driver_delta=np.zeros_like(q);driver_delta[variables]=solved.x.reshape(-1,3);delta=P@driver_delta
        np.testing.assert_array_equal(delta[locked],0.)
        result+=delta
        transport=0.
        if len(children):
            host=t[master_faces[hit]]
            moved=carried_positions(q,result,host,b,children)
            free_child=~locked[children]
            transport=float(np.linalg.norm(moved[free_child]-result[children[free_child]],axis=1).max(initial=0))
            result[children[free_child]]=moved[free_child]
            delta[children[free_child]]=moved[free_child]-q[children[free_child]]
        audits.append(dict(root=int(root),family=sorted(family),applied=True,rows=len(rows),driverVertices=len(variables),supportRadiusMm=radius,
            maximumMovementMm=float(np.linalg.norm(delta,axis=1).max(initial=0)),changedVertices=int((np.linalg.norm(delta,axis=1)>1e-8).sum()),
            minimumRestoredConstraintMarginMm=float((A@solved.x-bound).min(initial=0)),maximumCarriedOffsetTransportMm=transport))
    return result,audits
