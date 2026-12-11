"""Finite witnesses when whole-triangle planes contradict fixed exterior points."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,vstack

def witness_residual(points,bc,source,axis,coordinates,zero_rest=None,source_minimum=None):
    from zone_solve import triangle_frames
    from zone_contact_geometry import barycentric
    child,host=points;n=triangle_frames(host[None])[0]@coordinates
    normal=np.cross(host[1]-host[0],host[2]-host[0]);den=float(normal@n)
    if abs(den)<=1e-10*np.linalg.norm(normal):raise ValueError('Finite projection direction is parallel to the host')
    point=bc@child;gap=(point-host[0])@normal/den
    projected=point-gap[:,None]*n
    hb=np.stack([barycentric(p,host) for p in projected])
    rest=np.clip((bc@source[0]-hb@source[1])@axis,0.,.01) if source_minimum is None else np.full(len(bc),source_minimum)
    if zero_rest is not None:rest=np.where(zero_rest,0.,rest)
    return gap-rest

def witness_jacobian(points,bc,source,axis,coordinates,zero_rest=None,step=1e-4,source_minimum=None):
    values=witness_residual(points,bc,source,axis,coordinates,zero_rest,source_minimum)
    gradient=np.empty((len(bc),6,3))
    for vertex in range(6):
        for coordinate in range(3):
            plus=points.copy();minus=points.copy()
            plus.reshape(6,3)[vertex,coordinate]+=step;minus.reshape(6,3)[vertex,coordinate]-=step
            gradient[:,vertex,coordinate]=(witness_residual(plus,bc,source,axis,coordinates,zero_rest,source_minimum)-witness_residual(minus,bc,source,axis,coordinates,zero_rest,source_minimum))/(2*step)
    return values,gradient

def exterior_fixed_corner(points,axis,coordinates,child_fixed,host_fixed,source,tolerance=1e-6,source_minimum=None):
    from zone_solve import triangle_frames
    from zone_contact_geometry import barycentric
    if not host_fixed.all() or not child_fixed.any():return False
    child,host=points;n=triangle_frames(host[None])[0]@coordinates
    normal=np.cross(host[1]-host[0],host[2]-host[0]);den=float(normal@n)
    if abs(den)<=1e-8*np.linalg.norm(normal):return False
    rest=np.clip((source[0,:,None]-source[1,None,:])@axis,0.,.01) if source_minimum is None else source_minimum
    bad=child_fixed&np.any((child[:,None]-host[None,:])@n<rest-tolerance,axis=1)
    if not bad.any():return False
    for vertex in np.flatnonzero(bad):
        projected=child[vertex]-float((child[vertex]-host[0])@normal)/den*n
        hb=barycentric(projected,host)
        if (hb>=-1e-8).all():return False
    return True

def overlay(destination):
    file=Path(destination)/'zone_skin_clearance.py';code=file.read_text()
    marker="source_contact_rows(p,result,t,active_contacts,skin,cache=context.setdefault('sourceContactRowsCache',{}))"
    assert code.count(marker)==1
    code=code.replace(marker,marker[:-1]+',fixed=exact)')
    file.write_text(code)

def install(engine,prepared,destination):
    import zone_adaptive_contacts,zone_skin_clearance
    from native_alias_contact import native_positions,restore_alias_bounds
    from zone_solve import triangle_frames
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True);events=[]
    mesh=dict(np.load(Path(prepared)/'source.npz'));raw,valid=native_positions(mesh)
    namespace=dict(__file__=str(Path(engine)/'tools/zone-analysis/zone_adaptive_contacts.py'))
    exec(compile(Path(namespace['__file__']).read_text(),namespace['__file__'],'exec'),namespace)
    plain=namespace['source_contact_rows'];original=zone_adaptive_contacts.source_contact_rows
    def contact(p,q,t,pairs,skin,cache=None,fixed=None):
        cache={} if cache is None else cache
        result=original(p,q,t,pairs,skin,cache=cache)
        if result is None or fixed is None:return result
        C,b=result;deficit=b-C@q.ravel();authority=np.asarray(abs(C)@np.repeat(~fixed,3).astype(float)).ravel()
        hard=(deficit>1e-6)&(authority<1e-10)
        if not hard.any():return result
        records=[]
        for first,second in pairs:
            child,host=(second,first) if skin[first] else (first,second)
            evidence=cache.get((int(child),int(host)))
            if evidence is not None:records.append((int(child),int(host),evidence))
        if len(b)!=9*len(records):raise ValueError('Complete source contact row layout changed')
        parts=[];bounds=[]
        for index,(child,host,(source,axis,source_frame)) in enumerate(records):
            rows=slice(9*index,9*(index+1));points=q[t[[child,host]]];coordinates=source_frame@axis
            source_minimum=None
            eligible=hard[rows].any() and exterior_fixed_corner(points,axis,coordinates,fixed[t[child]],fixed[t[host]],source,source_minimum=source_minimum)
            if not eligible:parts.append(C[rows]);bounds.append(b[rows]);continue
            finite=plain(p,q,t,np.array([[child,host]]),skin,cache=cache)
            if finite is None:
                events.append(dict(childFace=child,hostFace=host,finiteWitnesses=0,reason='No current finite overlap; final geometry checks retained'));continue
            F,fb=finite
            if source_minimum is not None:fb=np.full(len(fb),source_minimum)
            (F,fb),changed=restore_alias_bounds((F,fb),raw,valid)
            n=triangle_frames(points[1:])[0]@coordinates
            child_columns=(t[child,:,None]*3+np.arange(3)).ravel()
            bc=np.einsum('nvi,i->nv',F[:,child_columns].toarray().reshape(-1,3,3),n)
            zero_rest=np.zeros(len(fb),bool)
            for _,_,row,_ in changed:zero_rest[row]=True
            residual,gradient=witness_jacobian(points,bc,source,axis,coordinates,zero_rest,source_minimum=source_minimum)
            vertices=np.tile(np.r_[t[child],t[host]],(len(bc),1))
            J=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(bc)),18),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(bc),3*len(p))).tocsr()
            parts.append(J);bounds.append(J@q.ravel()-residual)
            events.append(dict(childFace=child,hostFace=host,finiteWitnesses=len(bc),fixedExteriorWholePlaneConflict=True,skinOrUvMoved=False))
        if events:(dest/'finite-witness-events.json').write_text(json.dumps(events,indent=2))
        if not parts:return None
        return vstack(parts,format='csr'),np.concatenate(bounds)
    zone_adaptive_contacts.source_contact_rows=contact;zone_skin_clearance.source_contact_rows=contact
