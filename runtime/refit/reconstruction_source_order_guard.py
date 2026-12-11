"""Retain native source layer order after curved reconstruction.

Only reconstructed cloth interiors may move. Native controls, all skin,
topology, UVs and movement data remain unchanged. The source witness directions
are fixed, rather than rotating with the triangles being repaired.
"""
import time,numpy as np
from scipy.sparse import coo_matrix,diags,kron,eye,vstack
from zone_adaptive_contacts import axes_many
from mesh_crossings import crossing_pairs
from zone_contact_geometry import proper_mask
from zone_native_shells import detect,counterpart_contact
from bounded_contact_history import ContactHistory
from supported_panel_guide import shell_operator

def repair(mesh,zones,face_zone,solve,pair_mask=None,maximum_passes=6,progress=None):
    start=time.perf_counter();t=mesh['triangles'];p=mesh['position'];flat=mesh['nativeFlatPosition'];native=mesh['sourceFace']
    skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in face_zone]);cf=np.flatnonzero(~skin)
    fixed=np.zeros(len(p),bool);fixed[np.asarray(mesh['fixedNativeVertex'],int)]=True;fixed[np.unique(t[skin])]=True
    free=np.flatnonzero(~fixed);columns=(free[:,None]*3+np.arange(3)).ravel();shells=detect(mesh,zones);history=ContactHistory(flat[t],[])
    def contacts(q):
        pairs=cf[crossing_pairs(q[t[cf]],q[t[cf]],self_faces=t[cf])];pairs=np.unique(np.sort(pairs,axis=1),axis=0);pairs=pairs[pairs[:,0]<pairs[:,1]]
        if pair_mask is not None:pairs=pairs[pair_mask(pairs)]
        pairs=pairs[np.array([not counterpart_contact(shells,int(native[a]),int(native[b])) for a,b in pairs],bool)]
        pairs=pairs[proper_mask(q,t,pairs,source=flat)]
        return history.filter(q[t],pairs)
    q=p.copy();initial=len(contacts(q));stored={};records=[];last_solved_pairs=0
    if not initial:return q,dict(skipped=True,reason='No reconstructed source-order contact requiring inspection',seconds=time.perf_counter()-start,initialSourceRelativeContacts=0,finalSourceRelativeContacts=0,passes=[],nativeControlsAndSkinByteExact=True,topologyUvAndMovementUnchanged=True)
    K,mass=shell_operator(flat,t);energy=diags(np.maximum(mass,1e-6))+18.**2*K;Q=kron(energy[free][:,free],eye(3),format='csc');Q/=max(float(np.median(Q.diagonal())),1e-6)
    sv=mesh['boundarySpacingVertex'];sw=mesh['boundarySpacingWeight'];sn=len(sv);sr=np.repeat(np.arange(3*sn),sv.shape[1]);sc=(sv[:,None,:]*3+np.arange(3)[None,:,None]).ravel();S=coo_matrix((np.repeat(sw[:,None,:],3,axis=1).ravel(),(sr,sc)),shape=(3*sn,3*len(p))).tocsr();desired=mesh['boundarySpacingOffset'].ravel()
    for step in range(maximum_passes):
        pairs=contacts(q)
        if not len(pairs):break
        fresh=np.array([pair for pair in pairs if tuple(pair) not in stored],int).reshape(-1,2)
        if len(fresh):
            source=flat[t[fresh]];current=q[t[fresh]];axis=axes_many(source);length=np.linalg.norm(axis,axis=2);axis/=np.maximum(length[:,:,None],1e-20);a=np.einsum('fcj,fkj->fck',source[:,0],axis);b=np.einsum('fcj,fkj->fck',source[:,1],axis);forward=a.min(1)-b.max(1);backward=b.min(1)-a.max(1);gap=np.maximum(forward,backward);axis*=np.where(forward>=backward,1.,-1.)[:,:,None];valid=(length>1e-10)&(gap>=-1e-7);a=np.einsum('fcj,fkj->fck',current[:,0],axis);b=np.einsum('fcj,fkj->fck',current[:,1],axis);score=a.min(1)-b.max(1);best=np.argmax(np.where(valid,score,-np.inf),axis=1)
            for i,pair in enumerate(fresh):
                if valid[i,best[i]]:
                    n=axis[i,best[i]];bounds=np.minimum(.01,(source[i,0,:,None,:]-source[i,1,None,:,:])@n).ravel();stored[tuple(pair)]=(n,bounds)
        if not stored:break
        if len(stored)==last_solved_pairs:
            records.append(dict(step=step,sourceRelativeContacts=len(pairs),stoppedReason='No new source-feasible separating constraints; retaining last safe result'))
            break
        pairs2=np.asarray(list(stored),int);axis=np.asarray([stored[tuple(pair)][0] for pair in pairs2]);bounds=np.concatenate([stored[tuple(pair)][1] for pair in pairs2]);a=np.repeat(t[pairs2[:,0]],3,axis=1).ravel();b=np.tile(t[pairs2[:,1]],(1,3)).ravel();normal=np.repeat(axis,9,axis=0);vertices=np.c_[a,b];C=coo_matrix((np.stack([normal,-normal],axis=1).ravel(),(np.repeat(np.arange(len(a)),6),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(a),3*len(p))).tocsr();source_deficit=float(np.maximum(bounds-C@flat.ravel(),0).max(initial=0));assert source_deficit<1e-8
        C=vstack([C,S,-S],format='csr');bounds=np.r_[bounds,desired-.002/np.sqrt(3),-desired-.002/np.sqrt(3)];A=C[:,columns];rhs=bounds-C@p.ravel();authority=np.asarray(abs(A).sum(1)).ravel();blocked=(authority<1e-12)&(rhs>1e-6)
        if blocked.any():records.append(dict(step=step,blockedSourceControls=int(blocked.sum())));break
        try:delta,*_=solve(Q,A[authority>1e-12],rhs[authority>1e-12],1e-6,2000)
        except ValueError as error:records.append(dict(step=step,error=str(error)));break
        candidate=p.copy();candidate[free]+=delta.reshape(-1,3);np.testing.assert_array_equal(candidate[fixed],p[fixed]);a0=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);a1=np.cross(candidate[t[:,1]]-candidate[t[:,0]],candidate[t[:,2]]-candidate[t[:,0]]);flips=int(((np.linalg.norm(a0,axis=1)>1e-10)&((a0*a1).sum(1)<=0)).sum());remaining=len(contacts(candidate));record=dict(step=step,sourceRelativeContacts=remaining,retainedOrderedPairs=len(stored),newReversals=flips,maximumMovementMm=float(np.linalg.norm(candidate-p,axis=1).max(initial=0)),sourceFeasibilityDeficit=source_deficit);records.append(record)
        if progress:progress(record)
        if flips:break
        q=candidate
        last_solved_pairs=len(stored)
        if not remaining:break
    return q,dict(seconds=time.perf_counter()-start,initialSourceRelativeContacts=initial,finalSourceRelativeContacts=len(contacts(q)),passes=records,nativeControlsAndSkinByteExact=True,topologyUvAndMovementUnchanged=True)
