"""Source-ordered triangle separation with compatible exact attachments."""
import numpy as np
from scipy.sparse import coo_matrix,vstack
from zone_solve import triangle_frames
from zone_layer_crossings import finite_contact_rows


def axes(tri):
    a,b=tri;ea=np.roll(a,-1,axis=0)-a;eb=np.roll(b,-1,axis=0)-b
    na=np.cross(ea[0],ea[1]);nb=np.cross(eb[0],eb[1])
    return np.r_[na[None],nb[None],np.cross(ea[:,None],eb[None,:]).reshape(-1,3),np.cross(na,ea),np.cross(nb,eb)]


def axes_many(tri):
    ea=np.roll(tri[:,0],-1,axis=1)-tri[:,0];eb=np.roll(tri[:,1],-1,axis=1)-tri[:,1]
    na=np.cross(ea[:,0],ea[:,1]);nb=np.cross(eb[:,0],eb[:,1])
    return np.concatenate([na[:,None],nb[:,None],np.cross(ea[:,:,None],eb[:,None,:]).reshape(-1,9,3),np.cross(na[:,None],ea),np.cross(nb[:,None],eb)],axis=1)


def source_contact_rows(p,q,t,pairs,skin,cache=None):
    """Finite witnesses along a transported, source-proven separation axis."""
    from zone_contact_geometry import barycentric
    verts=[];values=[];bounds=[];records=[];cache={} if cache is None else cache
    for first,second in pairs:
        child,host=(second,first) if skin[first] else (first,second)
        key=(int(child),int(host))
        if key not in cache:
            source=p[t[[child,host]]]
            candidate=axes(source);length=np.linalg.norm(candidate,axis=1);candidate/=np.maximum(length[:,None],1e-20)
            pa=source[0]@candidate.T;pb=source[1]@candidate.T
            positive=pa.min(0)-pb.max(0);negative=pb.min(0)-pa.max(0);gap=np.where(length>1e-10,np.maximum(positive,negative),-np.inf);k=int(gap.argmax())
            cache[key]=None if gap[k]<-1e-7 else (source,candidate[k]*(1. if positive[k]>=negative[k] else -1.),triangle_frames(source[1:])[0].T)
        if cache[key] is not None:records.append((child,host,cache[key]))
    # Only target host frames change between passes. Batch each unique host
    # once, retaining the original source-axis choice and matrix operation order.
    hosts=np.unique([host for _,host,_ in records]);frames=dict(zip(hosts,triangle_frames(q[t[hosts]]))) if len(hosts) else {}
    for child,host,(source,axis,source_frame) in records:
        current=q[t[[child,host]]];frame=frames[host]@source_frame;n=frame@axis
        # A source separating plane proves one minimum distance between the
        # triangles. Re-evaluating source offsets at a target-projected bary-
        # centric point can invent positive gaps along originally touching
        # seams, and make neighboring contact constraints incompatible.
        source_minimum=min(.01,max(0.,float((source[0]@axis).min()-(source[1]@axis).max())))
        normal=np.cross(current[1,1]-current[1,0],current[1,2]-current[1,0]);den=float(normal@n)
        if abs(den)<=1e-8*np.linalg.norm(normal):
            # A source separating axis in the host plane cannot define a ray
            # projection onto that plane. Orthogonal projection would make
            # every measured gap zero while the panels still overlap.
            # Preserve their source order with an actual separating plane.
            for ai in range(3):
                for bi in range(3):
                    verts.append(np.r_[t[child],t[host]])
                    coefficient=np.zeros((6,3));coefficient[ai]=n;coefficient[3+bi]=-n;values.append(coefficient)
                    bounds.append(source_minimum)
            continue
        projected=current[0]-(((current[0]-current[1,0])@normal)/den)[:,None]*n
        host_at_child=np.stack([barycentric(point,current[1]) for point in projected]);polygon=list(np.eye(3))
        for j in range(3):
            previous=polygon;polygon=[]
            if not previous:break
            last=previous[-1];dl=float(last@host_at_child[:,j])
            for point in previous:
                d=float(point@host_at_child[:,j])
                if (d>=0)!=(dl>=0):polygon.append(last+(point-last)*dl/(dl-d))
                if d>=0:polygon.append(point)
                last,dl=point,d
        for bc in polygon:
            hb=bc@host_at_child;verts.append(np.r_[t[child],t[host]]);values.append(np.r_[bc,-hb][:,None]*n)
            bounds.append(source_minimum)
    if not verts:return None
    v=np.asarray(verts);coefficient=np.asarray(values)
    C=coo_matrix((coefficient.ravel(),(np.repeat(np.arange(len(v)),18),(v[:,:,None]*3+np.arange(3)).ravel())),shape=(len(v),3*len(p))).tocsr()
    return C,np.asarray(bounds)


def contact_rows(p,q,t,pairs,skin,fixed,ordering=None,cache=None):
    verts=[];values=[];bounds=[];fallback=[];records=[];cache={} if cache is None else cache
    for first,second in pairs:
        child,host=(second,first) if skin[first] else (first,second)
        key=(int(child),int(host))
        if key not in cache:
            source=p[t[[child,host]]];cache[key]=(source,axes(source),triangle_frames(source[1:])[0].T)
        records.append((child,host,cache[key]))
    hosts=np.unique([host for _,host,_ in records]);frames=dict(zip(hosts,triangle_frames(q[t[hosts]]))) if len(hosts) else {}
    current_all=q[t[np.asarray([[child,host] for child,host,_ in records],int).reshape(-1,2)]];current_axes=axes_many(current_all)
    for i,(child,host,(source,source_axes,source_frame)) in enumerate(records):
        current=current_all[i];frame=frames[host]@source_frame
        candidate=np.r_[source_axes@frame.T,current_axes[i]];length=np.linalg.norm(candidate,axis=1);candidate/=np.maximum(length[:,None],1e-20)
        reference=source@frame.T;pa=reference[0]@candidate.T;pb=reference[1]@candidate.T
        pos=pa.min(0)-pb.max(0);neg=pb.min(0)-pa.max(0);direction=np.where(pos>=neg,1.,-1.);candidate*=direction[:,None]
        gap=np.maximum(pos,neg);valid=(length>1e-10)&(gap>=-1e-7)
        # A coplanar source normal carries no separating information. Use an
        # in-plane source separating axis instead; preserve touching source
        # corners while requiring clearance between separated corner pairs.
        source_pair=(reference[0,:,None,:]-reference[1,None,:,:])@candidate.T
        valid&=source_pair.max((0,1))>1e-7
        # This strategy may select a different compatible source axis, but it
        # must retain the same minimum-gap semantics as source_contact_rows.
        pair_bound=np.broadcast_to(np.minimum(.01,np.maximum(gap,0.)),source_pair.shape)
        # At a shared corner the global minimum is zero. Keep that corner
        # free to touch without collapsing every separated pair to zero.
        if np.any(np.all(source[0,:,None,:] == source[1,None,:,:], axis=2)):
            pair_bound=np.where(gap<=1e-7,np.clip(source_pair,0.,.01),pair_bound)
        ac=current[0]@candidate.T;bc=current[1]@candidate.T;fa,fb=fixed[t[child]],fixed[t[host]]
        if fa.any() and fb.any():valid&=((ac[fa,None,:]-bc[None,fb,:])>=pair_bound[fa][:,fb]-1e-6).all((0,1))
        if not valid.any():fallback.append((child,host));continue
        deficit=pair_bound-(ac[:,None,:]-bc[None,:,:]);cost=np.where(valid,deficit.max((0,1)),np.inf);k=int(cost.argmin());n=candidate[k]
        for ai,a in enumerate(t[child]):
            for bi,b in enumerate(t[host]):
                verts.append([a,b]);values.append([n,-n]);bounds.append(pair_bound[ai,bi,k])
    data=None
    if verts:
        v=np.asarray(verts);coefficient=np.asarray(values)
        C=coo_matrix((coefficient.ravel(),(np.repeat(np.arange(len(v)),6),(v[:,:,None]*3+np.arange(3)).ravel())),shape=(len(v),3*len(p))).tocsr();data=C,np.asarray(bounds)
    if fallback:
        finite=finite_contact_rows(p,q,t,np.asarray(fallback,int),skin,ordering=ordering)
        if finite is not None:data=finite if data is None else (vstack([data[0],finite[0]],format='csr'),np.r_[data[1],finite[1]])
    return data
