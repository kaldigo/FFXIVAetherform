"""Conservative moving-triangle neighbour lists for repeated clearance checks.

The expansion is only a search-cache margin. Current intersections always use
the original tolerance. If summed coordinate motion exceeds the margin, every
potential pair is rebuilt before testing; no deformation is limited or omitted.
"""
import numpy as np
from scipy.spatial import cKDTree
from mesh_crossings import crossing_pairs,paired_intersections


class CrossingCache:
    def __init__(self,max_candidates=2_000_000):
        self.reference=None;self.rebuilds=0;self.queries=0;self.disabled=False;self.max_candidates=max_candidates

    def build(self,a,b,self_faces,tolerance,padding=None,attempt=0):
        amin,amax=a.min(1),a.max(1);bmin,bmax=b.min(1),b.max(1)
        self.padding=max(1e-3,.5*float(np.median(np.r_[np.linalg.norm(amax-amin,axis=1),np.linalg.norm(bmax-bmin,axis=1)]))) if padding is None else padding
        expansion=tolerance+self.padding
        centres=b.mean(1);radius=np.linalg.norm(b-centres[:,None],axis=2).max(1);tree=cKDTree(centres)
        ca=a.mean(1);ra=np.linalg.norm(a-ca[:,None],axis=2).max(1);result=[];count=0;self.rebuilds+=1
        for start in range(0,len(a),1000):
            neighbors=tree.query_ball_point(ca[start:start+1000],ra[start:start+1000]+radius.max()+expansion)
            ia=np.repeat(np.arange(start,start+len(neighbors)),[len(n) for n in neighbors])
            if not len(ia):continue
            ib=np.concatenate(neighbors).astype(int)
            if self_faces is not None:
                keep=ia<ib;ia,ib=ia[keep],ib[keep]
            keep=np.all(amin[ia]<=bmax[ib]+expansion,axis=1)&np.all(bmin[ib]<=amax[ia]+expansion,axis=1);ia,ib=ia[keep],ib[keep]
            if self_faces is not None and len(ia):
                keep=~np.any(self_faces[ia,:,None]==self_faces[ib,None,:],axis=(1,2));ia,ib=ia[keep],ib[keep]
            if len(ia):
                count+=len(ia)
                if count>self.max_candidates:
                    if attempt<2 and self.padding>1e-3:
                        # Reduce only the conservative reuse margin, never the
                        # actual intersection tolerance. Subsequent motion is
                        # checked against this smaller margin before reuse.
                        smaller=max(1e-3,self.padding*.25)
                        result.clear()
                        del ia,ib,neighbors,tree,centres,radius,ca,ra
                        return self.build(a,b,self_faces,tolerance,smaller,attempt+1)
                    # Bound cache memory, retaining the complete uncached check
                    # for exceptionally dense geometry in the same solver.
                    self.disabled=True;self.reference=None;self.candidates=np.empty((0,2),int);return
                result.append(np.c_[ia,ib])
        self.candidates=np.concatenate(result) if result else np.empty((0,2),int)
        self.reference=(a.copy(),b.copy());self.faces=None if self_faces is None else self_faces.copy();self.tolerance=tolerance

    def query(self,a,b,self_faces=None,tolerance=1e-8):
        self.queries+=1
        if not len(a) or not len(b):return np.empty((0,2),int)
        if self.disabled:return crossing_pairs(a,b,self_faces,tolerance)
        valid=self.reference is not None and self.reference[0].shape==a.shape and self.reference[1].shape==b.shape and self.tolerance==tolerance
        if valid:valid=(self_faces is None and self.faces is None) or (self_faces is not None and self.faces is not None and np.array_equal(self_faces,self.faces))
        if valid:
            # The centroid query uses Euclidean balls. Component-wise motion
            # would underestimate diagonal displacement and could miss a pair.
            da=float(np.linalg.norm(a-self.reference[0],axis=2).max(initial=0.));db=float(np.linalg.norm(b-self.reference[1],axis=2).max(initial=0.));valid=da+db<=self.padding*(1-1e-12)
        if not valid:self.build(a,b,self_faces,tolerance)
        if self.disabled:return crossing_pairs(a,b,self_faces,tolerance)
        amin,amax=a.min(1),a.max(1);bmin,bmax=b.min(1),b.max(1);result=[]
        for start in range(0,len(self.candidates),100000):
            pair=self.candidates[start:start+100000];ia,ib=pair.T
            keep=np.all(amin[ia]<=bmax[ib]+tolerance,axis=1)&np.all(bmin[ib]<=amax[ia]+tolerance,axis=1);ia,ib=ia[keep],ib[keep]
            if len(ia):
                hit=paired_intersections(a[ia],b[ib],tolerance)
                if hit.any():result.append(np.c_[ia[hit],ib[hit]])
        return np.concatenate(result) if result else np.empty((0,2),int)
