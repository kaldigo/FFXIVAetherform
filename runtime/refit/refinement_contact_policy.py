"""Bound existing rendered cloth contacts without locking their material footprint.

Independent new pairs and deeper contacts remain failures. Contacts detected
before float32 packing are checked again against the actual rendered geometry.
"""
import numpy as np
from bounded_contact_history import ContactHistory,depth
from zone_contact_geometry import proper
from native_precision_contact_neighborhood import uncertainty

class SlidingClothHistory(ContactHistory):
    def __init__(self,rest,poses):
        super().__init__(rest,poses);self.sliding_proofs={};self.native_disjoint={};self.reference_depths={};self.last_pair_tests={};self.decision_cache_hits=0
    def filter(self,q,pairs):
        pairs=np.asarray(pairs,int).reshape(-1,2);rejected=[]
        for a,b in pairs:
            key=(int(a),int(b));signature=q[a].tobytes()+q[b].tobytes();cached=self.last_pair_tests.get(key)
            if cached is not None and cached[0]==signature:
                intersects,inherited=cached[1:];self.decision_cache_hits+=1
            else:
                intersects=proper(q[a],q[b]);inherited=bool(intersects and self.inherited_pair(q,a,b))
                self.last_pair_tests[key]=(signature,intersects,inherited)
            if not intersects:self.native_disjoint[key]=dict(pair=list(key),properInPassedNativeGeometry=False)
            self.raw+=int(intersects);self.inherited+=int(inherited)
            rejected.append(intersects and not inherited)
        return pairs[np.asarray(rejected,bool)]
    def inherited_pair(self,q,a,b):
        key=(int(a),int(b));grid=2*max(uncertainty(q[a]),uncertainty(q[b]))
        if key not in self.reference_depths:
            self.reference_depths[key]=depth(self.rest[a],self.rest[b]) if proper(self.rest[a],self.rest[b]) else None
        reference=self.reference_depths[key]
        if grid<=1e-3 and reference is not None:
            current=depth(q[a],q[b])
            if current<=reference+grid:
                self.sliding_proofs[key]=dict(pair=list(key),actualRenderedReferencePair=True,maximumReferenceDepthMm=reference,candidateDepthMm=current,nativeGridBoundMm=grid,materialFootprintMayMove=True)
                return True
        return super().inherited_pair(q,a,b)
    def report(self):
        result=super().report();result.update(method='Exact rendered cloth-pair history with non-growing depth; proper intersection rechecked after native packing',slidingPairs=len(self.sliding_proofs),slidingProofs=list(self.sliding_proofs.values()),nonIntersectingNativePairs=len(self.native_disjoint),nonIntersectingNativeProofs=list(self.native_disjoint.values()),nativeParentBlanketExclusions=False,globalToleranceChanged=False,exactPairDecisionCacheEntries=len(self.last_pair_tests),exactPairDecisionCacheHits=self.decision_cache_hits,cacheInvalidation='Exact triangle-coordinate bytes; one current entry per pair, never array identity')
        return result
