"""Account for host-frame motion in transported contact constraints."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix

def frame_gradient(host,vector,coordinates):
    e1=host[:,1]-host[:,0];e2=host[:,2]-host[:,0];length=np.linalg.norm(e1,axis=1);x=e1/length[:,None]
    cross=np.cross(e1,e2);size=np.linalg.norm(cross,axis=1);z=cross/size[:,None];k=coordinates
    gx=k[:,0,None]*vector+k[:,1,None]*np.cross(vector,z)
    gz=k[:,1,None]*np.cross(x,vector)+k[:,2,None]*vector
    gc=(gz-z*np.sum(z*gz,axis=1)[:,None])/size[:,None]
    h1=(gx-x*np.sum(x*gx,axis=1)[:,None])/length[:,None]+np.cross(e2,gc);h2=np.cross(gc,e1)
    return np.stack((-h1-h2,h1,h2),axis=1)

def install(engine,prepared,output,full_separation=False):
    import zone_adaptive_contacts,zone_skin_clearance
    from native_alias_contact import native_positions,restore_alias_bounds
    from zone_solve import triangle_frames
    mesh=dict(np.load(Path(prepared)/'source.npz'));raw,valid=native_positions(mesh);dest=Path(output);dest.mkdir(exist_ok=True,parents=True);events=[]
    code=(Path(engine)/'tools/zone-analysis/zone_adaptive_contacts.py').read_text()
    if full_separation:
        marker='        if abs(den)<=1e-8*np.linalg.norm(normal):';assert code.count(marker)==1
        code=code.replace(marker,'        if True:  # Full finite-triangle SAT order; no moving projection polygon')
        marker='            positive=pa.min(0)-pb.max(0);negative=pb.min(0)-pa.max(0);gap=np.where(length>1e-10,np.maximum(positive,negative),-np.inf);k=int(gap.argmax())'
        assert code.count(marker)==1
        code=code.replace(marker,"            positive=pa.min(0)-pb.max(0);negative=pb.min(0)-pa.max(0)\n            extent=np.max(np.abs((source[0,:,None,:]-source[1,None,:,:])@candidate.T),axis=(0,1))\n            gap=np.where((length>1e-10)&(extent>1e-7),np.maximum(positive,negative),-np.inf);k=int(gap.argmax())")
    marker='    verts=[];values=[];bounds=[];records=[];cache={} if cache is None else cache'
    assert code.count(marker)==1;code=code.replace(marker,marker+';jacobian_coordinates=[]')
    marker='                    verts.append(np.r_[t[child],t[host]])';assert code.count(marker)==1
    code=code.replace(marker,marker+';jacobian_coordinates.append(source_frame@axis)')
    marker='            hb=bc@host_at_child;verts.append(np.r_[t[child],t[host]]);values.append(np.r_[bc,-hb][:,None]*n)';assert code.count(marker)==1
    code=code.replace(marker,marker+';jacobian_coordinates.append(source_frame@axis)')
    marker='    return C,np.asarray(bounds)';assert code.count(marker)==1
    code=code.replace(marker,'    return contact_linearization(C,np.asarray(bounds),v,coefficient,np.asarray(jacobian_coordinates),q)')
    namespace=dict(__file__=str(dest/'source-contact-jacobian.py'))
    def linearize(C,b,vertices,coefficient,coordinates,q):
        (C,b),changed=restore_alias_bounds((C,b),raw,valid)
        frame=triangle_frames(q[vertices[:,3:]]);n=np.einsum('nij,nj->ni',frame,coordinates)
        bary=np.einsum('nci,ni->nc',coefficient,n)
        vector=np.einsum('nc,nci->ni',bary,q[vertices])
        gradient=frame_gradient(q[vertices[:,3:]],vector,coordinates)
        columns=(vertices[:,3:,None]*3+np.arange(3)).ravel();G=coo_matrix((gradient.ravel(),(np.repeat(np.arange(len(b)),9),columns)),shape=C.shape).tocsr()
        J=(C+G).tocsr();bound=b+G@q.ravel()
        events.append(dict(rows=len(b),restoredNativeCoincidenceRows=len(changed),maximumFrameDerivative=float(np.abs(G.data).max(initial=0))))
        if len(events)%10==1:(dest/'events.json').write_text(json.dumps(events,indent=2))
        return J,bound
    namespace['contact_linearization']=linearize;exec(compile(code,namespace['__file__'],'exec'),namespace)
    (dest/'source-contact-jacobian.py').write_text(code)
    # Replace the alias wrapper only after restoring its native coincidence
    # bounds above, before differentiating. A linearized RHS is not a rest gap.
    zone_adaptive_contacts.source_contact_rows=namespace['source_contact_rows'];zone_skin_clearance.source_contact_rows=namespace['source_contact_rows']
