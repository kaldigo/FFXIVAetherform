"""Fixed world-space separation witnesses for refinement of an existing fit.

The current full fit is a feasible reference. Its axes must not be rotated by
the damaged candidate host frame whose contact is being repaired.
"""
import numpy as np
from scipy.sparse import coo_matrix
from zone_adaptive_contacts import axes_many

class WitnessRows:
    def __init__(self,position):self.position=position.copy();self.cache={};self.maximum_reference_deficit=0.
    def rows(self,p,q,t,pairs,skin,*args,**kwargs):
        pairs=np.asarray(pairs,int).reshape(-1,2)
        if not len(pairs):return None
        ordered=np.array([(b,a) if skin[a] else (a,b) for a,b in pairs],int)
        fresh=np.asarray([pair for pair in ordered if tuple(pair) not in self.cache],int).reshape(-1,2)
        if len(fresh):
            source=self.position[t[fresh]];current=q[t[fresh]];axis=np.concatenate([axes_many(source),axes_many(current)],axis=1)
            length=np.linalg.norm(axis,axis=2);axis/=np.maximum(length[:,:,None],1e-20)
            a=np.einsum('fcj,fkj->fck',source[:,0],axis);b=np.einsum('fcj,fkj->fck',source[:,1],axis)
            forward=a.min(1)-b.max(1);backward=b.min(1)-a.max(1);gap=np.maximum(forward,backward)
            axis*=np.where(forward>=backward,1.,-1.)[:,:,None]
            best=np.where(length>1e-10,gap,-np.inf).max(1)
            valid=(length>1e-10)&(gap>=np.minimum(best,-1e-7)[:,None]-1e-9)
            bounds=np.minimum(.01,np.einsum('fcj,fkj->fck',source[:,0],axis)[:,:,None,:]-np.einsum('fcj,fkj->fck',source[:,1],axis)[:,None,:,:])
            actual=np.einsum('fcj,fkj->fck',current[:,0],axis)[:,:,None,:]-np.einsum('fcj,fkj->fck',current[:,1],axis)[:,None,:,:]
            score=np.where(valid,(bounds-actual).max((1,2)),np.inf);choice=score.argmin(1)
            if not np.isfinite(score[np.arange(len(fresh)),choice]).all():raise ValueError('Existing-fit contact witness has no nondegenerate separating direction')
            for i,pair in enumerate(fresh):self.cache[tuple(pair)]=(axis[i,choice[i]],bounds[i,:,:,choice[i]].ravel())
        normal=np.asarray([self.cache[tuple(pair)][0] for pair in ordered]);bound=np.concatenate([self.cache[tuple(pair)][1] for pair in ordered])
        a=np.repeat(t[ordered[:,0]],3,axis=1).ravel();b=np.tile(t[ordered[:,1]],(1,3)).ravel();n=np.repeat(normal,9,axis=0);vertices=np.c_[a,b]
        C=coo_matrix((np.stack([n,-n],axis=1).ravel(),(np.repeat(np.arange(len(a)),6),(vertices[:,:,None]*3+np.arange(3)).ravel())),shape=(len(a),3*len(p))).tocsr()
        deficit=float(np.maximum(bound-C@self.position.ravel(),0).max(initial=0));self.maximum_reference_deficit=max(self.maximum_reference_deficit,deficit)
        if deficit>1e-8:raise ValueError('Refinement separation row excludes its reference witness')
        return C,bound
    def report(self):return dict(method='Existing full-fit world-space separating axes; no candidate-frame rotation; exact rendered face pairs',retainedPairs=len(self.cache),maximumReferenceDeficitMm=self.maximum_reference_deficit,contactHistoryAndGapTolerancesUnchanged=True)

def install(position):
    import zone_skin_clearance
    factory=WitnessRows(position);previous={name:getattr(zone_skin_clearance,name) for name in ['source_contact_rows','contact_rows']}
    for name in previous:setattr(zone_skin_clearance,name,factory.rows)
    def restore():
        for name,value in previous.items():setattr(zone_skin_clearance,name,value)
    return factory,restore
