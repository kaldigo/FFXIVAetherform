"""Conservative per-radius search buckets for the unchanged crossing cache."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def build(self,a,b,self_faces,tolerance,padding=None,attempt=0):
    amin,amax=a.min(1),a.max(1);bmin,bmax=b.min(1),b.max(1)
    self.padding=max(1e-3,.5*float(np.median(np.r_[np.linalg.norm(amax-amin,axis=1),np.linalg.norm(bmax-bmin,axis=1)]))) if padding is None else padding
    expansion=tolerance+self.padding
    # Balls enclose whole AABBs, not just triangle vertices. With sqrt(3)
    # times the coordinate expansion, every expanded-AABB overlap is found,
    # including diagonal near contacts and the unchanged reuse-motion bound.
    centres=(bmin+bmax)*.5;radius=np.linalg.norm(bmax-bmin,axis=1)*.5
    ca=(amin+amax)*.5;ra=np.linalg.norm(amax-amin,axis=1)*.5
    labels=np.floor(np.log2(np.maximum(radius,1e-12))).astype(int)
    buckets=[]
    for label in np.unique(labels):
        ids=np.flatnonzero(labels==label)
        buckets.append((ids,cKDTree(centres[ids]),float(radius[ids].max())))
    result=[];count=0;raw_candidates=0;self.rebuilds+=1
    for start in range(0,len(a),1000):
        aa=[];bb=[]
        for ids,tree,maximum in buckets:
            neighbours=tree.query_ball_point(ca[start:start+1000],ra[start:start+1000]+maximum+np.sqrt(3.)*expansion)
            ia=np.repeat(np.arange(start,start+len(neighbours)),[len(n) for n in neighbours])
            if not len(ia):continue
            ib=ids[np.concatenate(neighbours).astype(int)];raw_candidates+=len(ia)
            if self_faces is not None:
                keep=ia<ib;ia,ib=ia[keep],ib[keep]
            keep=np.all(amin[ia]<=bmax[ib]+expansion,axis=1)&np.all(bmin[ib]<=amax[ia]+expansion,axis=1);ia,ib=ia[keep],ib[keep]
            if self_faces is not None and len(ia):
                keep=~np.any(self_faces[ia,:,None]==self_faces[ib,None,:],axis=(1,2));ia,ib=ia[keep],ib[keep]
            if len(ia) and hasattr(self,'inheritedNativeFaces'):
                from inherited_pair_cache import filter_pairs
                ia,ib=filter_pairs(self,ia,ib)
            if len(ia):aa.append(ia);bb.append(ib)
        if not aa:continue
        ia=np.concatenate(aa);ib=np.concatenate(bb);order=np.lexsort((ib,ia));block=np.c_[ia[order],ib[order]]
        count+=len(block)
        if count>self.max_candidates:
            if attempt<2 and self.padding>1e-3:
                smaller=max(1e-3,self.padding*.25)
                result.clear();del aa,bb,ia,ib,order,block,buckets
                return build(self,a,b,self_faces,tolerance,smaller,attempt+1)
            self.disabled=True;self.reference=None;self.candidates=np.empty((0,2),int)
            _record(dict(disabled=True,buckets=len(buckets),rawCandidates=raw_candidates,retained=count,padding=self.padding));return
        result.append(block)
    self.candidates=np.concatenate(result) if result else np.empty((0,2),int)
    self.reference=(a.copy(),b.copy());self.faces=None if self_faces is None else self_faces.copy();self.tolerance=tolerance
    _record(dict(disabled=False,buckets=len(buckets),rawCandidates=raw_candidates,retained=count,padding=self.padding))

_destination=None;_events=[]
def _record(row):
    if _destination is not None:
        _events.append(row)
        (_destination/'builds.json').write_text(json.dumps(_events,indent=2))

def install(destination):
    from mesh_crossings_cache import CrossingCache
    global _destination,_events
    _destination=Path(destination);_destination.mkdir(parents=True,exist_ok=True);_events=[]
    CrossingCache.build=build
