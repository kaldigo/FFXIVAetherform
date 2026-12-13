"""Conforming edge-length refinement with explicit native barycentric lineage."""
import numpy as np


def split_cells(v,t,bary,parent,midpoints,marked, *, shared_faces=False):
    """Emit the same conforming cases in input order using batched gathers."""
    count=1+marked.sum(1);start=np.r_[0,np.cumsum(count[:-1])]
    vertices=np.c_[t,midpoints]
    coords=np.concatenate((bary,(bary+bary[:,[1,2,0]])/2),axis=1)
    nt=np.empty((int(count.sum()),3),dtype=t.dtype);nb=np.empty((len(nt),3,3),dtype=bary.dtype);nf=np.repeat(parent,count)
    def emit(ids,cells):
        if not len(ids):return
        cells=np.asarray(cells,int);rows=start[ids,None]+np.arange(len(cells))
        nt[rows]=vertices[ids[:,None,None],cells[None]]
        nb[rows]=coords[ids[:,None,None],cells[None]]
    emit(np.flatnonzero(count==1),[[0,1,2]])
    emit(np.flatnonzero(count==4),[[0,3,5],[3,1,4],[5,4,2],[3,4,5]])
    for a in range(3):
        b=(a+1)%3;c=(a+2)%3;m=3+a;n=3+b
        emit(np.flatnonzero((count==2)&marked[:,a]),[[a,m,c],[m,b,c]])
        ids=np.flatnonzero((count==3)&marked[:,a]&marked[:,b])
        if not len(ids):continue
        left=np.linalg.norm(v[vertices[ids,a]]-v[vertices[ids,n]],axis=1)
        right=np.linalg.norm(v[vertices[ids,m]]-v[vertices[ids,c]],axis=1)
        # A tie must select the same physical diagonal under reverse winding.
        first=left<=right
        if shared_faces:
            first &= (left!=right)|(vertices[ids,a]<vertices[ids,c])
        emit(ids[first],[[m,b,n],[a,m,n],[a,n,c]])
        emit(ids[~first],[[m,b,n],[a,m,c],[m,n,c]])
    return nt,nb,nf


def interface_membership(points,segments):
    """Exact segment tests once per vertex, packed into integer bit sets."""
    result=np.zeros((len(points),(len(segments)+63)//64),dtype=np.uint64)
    points=points[:,None,:]
    for i,(a,b) in enumerate(segments):
        vector=b-a;den=float(vector@vector)
        if den<1e-20:continue
        delta=points-a;u=np.clip(np.einsum('nki,i->nk',delta,vector)/den,0,1)
        on=(np.linalg.norm(delta-u[:,:,None]*vector,axis=2)<.001).all(1)
        result[on,i//64]|=np.uint64(1)<<np.uint64(i%64)
    return result


def refine(v,t,max_edge,source_interfaces=None,interface_max_edge=None, *, locked_edges=None, shared_faces=False):
    if np.any(np.asarray(max_edge)<=0):raise ValueError('Edge limits must be positive')
    interfaces=source_interfaces is not None and len(source_interfaces)>0
    if interfaces:
        if interface_max_edge is None or interface_max_edge<=0:raise ValueError('Shared body interfaces need a positive common edge limit')
        membership=interface_membership(v,source_interfaces)
    parent=np.arange(len(t));bary=np.repeat(np.eye(3)[None],len(t),axis=0)
    for _ in range(24):
        edges=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=-1)
        length=np.linalg.norm(v[edges[...,0]]-v[edges[...,1]],axis=-1)
        limit=max_edge if np.isscalar(max_edge) else np.asarray(max_edge)[parent,None]
        if interfaces:
            protected=np.any((membership[edges[...,0]]&membership[edges[...,1]])!=0,axis=2)
            limit=np.broadcast_to(np.asarray(limit,float),length.shape).copy()
            limit[protected]=interface_max_edge
        base=len(v);keys=edges[...,0].astype(np.int64)*base+edges[...,1]
        if locked_edges is not None and len(locked_edges):
            # An immutable base can be longer than twice the requested spacing.
            # Its two flanks need a compatible stopping length on both incident faces.
            floor = np.zeros(len(v))
            left,right = locked_edges.T
            span = np.linalg.norm(v[left]-v[right],axis=1)
            np.maximum.at(floor,left,span)
            np.maximum.at(floor,right,span)
            limit = np.maximum(limit, floor[edges].max(axis=2))
        selected_keys=np.unique(keys[length>limit])
        if locked_edges is not None and len(locked_edges):
            locked=np.sort(locked_edges,axis=1)
            selected_keys=np.setdiff1d(selected_keys,locked[:,0]*base+locked[:,1])
        if not len(selected_keys):return v,t,parent,bary
        selected=np.c_[selected_keys//base,selected_keys%base]
        index=np.searchsorted(selected_keys,keys);marked=(index<len(selected_keys))&(selected_keys[np.minimum(index,len(selected_keys)-1)]==keys)
        midpoints=base+index
        # Unmarked midpoint slots are never consumed by any split case.
        midpoints[~marked]=0
        added=(v[selected[:,0]]+v[selected[:,1]])/2
        v=np.concatenate((v,added))
        if interfaces:membership=np.concatenate((membership,interface_membership(added,source_interfaces)))
        t,bary,parent=split_cells(v,t,bary,parent,midpoints,marked,shared_faces=shared_faces)
    raise ValueError('Edge refinement did not converge')


if __name__=='__main__':
    import argparse
    from pathlib import Path
    from reference_surface import weld
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',default='outputs/vanilla-reference-v1/vanilla-reference.npz')
    p.add_argument('--skin-edge',type=float,default=5.);p.add_argument('--cloth-edge',type=float,default=2.)
    p.add_argument('--output',required=True);a=p.parse_args()
    r=np.load(a.reference);v,t=weld(r['sourcePosition'])
    limit=np.where(np.char.find(r['sourceGroups'],'smallclothes')>=0,a.cloth_edge,a.skin_edge)
    limit[np.char.endswith(r['sourceGroups'],'_cap')]=a.skin_edge
    v,t,parent,bary=refine(v,t,limit)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,position=v,triangles=t,sourceFace=parent,sourceBarycentric=bary)
    print('Vertices:',len(v),'triangles:',len(t))
