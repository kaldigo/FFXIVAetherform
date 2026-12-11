"""Finite witnesses when whole-triangle planes contradict fixed exterior points."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,vstack
from finite_projected_contacts import witness_residual,witness_jacobian,exterior_fixed_corner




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
        # Finite witnesses replace only geometrically incompatible conservative planes.
        records=[]
        for first,second in pairs:
            child,host=(second,first) if skin[first] else (first,second)
            evidence=cache.get((int(child),int(host)))
            if evidence is not None:records.append((int(child),int(host),evidence))
        if len(b)!=9*len(records):raise ValueError('Complete source contact row layout changed')
        parts=[];bounds=[]
        for index,(child,host,(source,axis,source_frame)) in enumerate(records):
            rows=slice(9*index,9*(index+1));points=q[t[[child,host]]];coordinates=source_frame@axis;rest_axis=axis.copy()
            # The constant SAT minimum is a useful diagnostic, but replacing
            # local finite rest samples with it regresses supported cloth shape.
            # Retain the validated finite-sample rest field in the general path.
            source_minimum=None
            # Preserve the established conservative contact envelope where it
            # is compatible. Finite footprints resolve edge-on directions and
            # authoritative fixed corners outside a finite host triangle.
            old_normal=np.cross(points[1,1]-points[1,0],points[1,2]-points[1,0])
            old_direction=triangle_frames(points[1:])[0]@coordinates
            edge_on=abs(float(old_normal@old_direction))<=1e-8*np.linalg.norm(old_normal)
            fixed_exterior=hard[rows].any() and exterior_fixed_corner(points,axis,coordinates,fixed[t[child]],fixed[t[host]],source,source_minimum=source_minimum)
            if not edge_on and not fixed_exterior:
                parts.append(C[rows]);bounds.append(b[rows]);continue
            finite_cache=cache;body_normal=False
            if skin[host]:
                native=int(mesh['sourceFace'][host]);native_triangle=mesh['sourcePosition'][native]
                native_cross=np.cross(native_triangle[1]-native_triangle[0],native_triangle[2]-native_triangle[0])
                winding=float(np.sign(native_cross@mesh['sourceNormal'][native].mean(0)))
                if winding:
                    coordinates=np.array([0.,0.,winding]);axis=triangle_frames(source[1:])[0]@coordinates
                    finite_cache={(child,host):(source,axis,source_frame)};body_normal=True
            normal=np.cross(points[1,1]-points[1,0],points[1,2]-points[1,0]);direction=triangle_frames(points[1:])[0]@coordinates
            eligible=abs(float(normal@direction))>1e-8*np.linalg.norm(normal)
            if not eligible:
                from finite_edge_on_contacts import rows as edge_on_rows
                projected=edge_on_rows(p,q,t,child,host,source,rest_axis,coordinates,raw,valid,source_minimum=source_minimum)
                if projected is not None:parts.append(projected[0]);bounds.append(projected[1])
                events.append(dict(childFace=child,hostFace=host,edgeOnFiniteWitnesses=0 if projected is None else len(projected[1]),infinitePlaneRowsUsed=False))
                continue
            finite=plain(p,q,t,np.array([[child,host]]),skin,cache=finite_cache)
            if finite is None:
                events.append(dict(childFace=child,hostFace=host,finiteWitnesses=0,reason='No current finite overlap; final geometry checks retained'));continue
            F,fb=finite
            # A target-projected sample cannot redefine source rest spacing.
            if source_minimum is not None:fb=np.full(len(fb),source_minimum)
            (F,fb),changed=restore_alias_bounds((F,fb),raw,valid)
            n=triangle_frames(points[1:])[0]@coordinates
            child_columns=(t[child,:,None]*3+np.arange(3)).ravel()
            bc=np.einsum('nvi,i->nv',F[:,child_columns].toarray().reshape(-1,3,3),n)
            zero_rest=np.zeros(len(fb),bool)
            for _,_,row,_ in changed:zero_rest[row]=True
            from finite_contact_jacobian import fast_witness_jacobian
            residual,gradient=fast_witness_jacobian(points,bc,source,rest_axis,coordinates,zero_rest,source_minimum=source_minimum)
            vertices=np.tile(np.r_[t[child],t[host]],(len(bc),1))
            J=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(bc)),18),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(bc),3*len(p))).tocsr()
            parts.append(J);bounds.append(J@q.ravel()-residual)
            events.append(dict(childFace=child,hostFace=host,finiteWitnesses=len(bc),finiteSurfaceProjection=True,skinSurfaceNormal=body_normal,skinOrUvMoved=False))
        if events:(dest/'finite-witness-events.json').write_text(json.dumps(events,indent=2))
        if not parts:return None
        return vstack(parts,format='csr'),np.concatenate(bounds)
    zone_adaptive_contacts.source_contact_rows=contact;zone_skin_clearance.source_contact_rows=contact
