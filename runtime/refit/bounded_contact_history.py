"""Non-growing contact history on exact rendered triangles, with raw evidence.

No native-parent blanket exclusions: a proposed contact must remain inside the
baseline barycentric footprint on BOTH triangles, and cannot deepen beyond the
native float32 coordinate grid. New face pairs/regions remain constrained.
"""
import hashlib
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from zone_contact_geometry import proper,barycentric
from native_precision_contact_neighborhood import intersection_points,uncertainty

def footprint(a,b):
 n=np.cross(a[1]-a[0],a[2]-a[0]);m=np.cross(b[1]-b[0],b[2]-b[0]);ln=np.linalg.norm(n);lm=np.linalg.norm(m)
 if min(ln,lm)<1e-12:return np.empty((0,3))
 n/=ln;m/=lm
 if np.linalg.norm(np.cross(n,m))<1e-9 and abs((b-a[0])@n).max()<=1e-6:
  axes=[i for i in range(3) if i!=int(np.argmax(abs(n)))];clip=b[:,axes];orientation=np.cross(clip[1]-clip[0],clip[2]-clip[0]);polygon=list(a)
  for i in range(3):
   if not polygon:break
   edge=clip[(i+1)%3]-clip[i];side=lambda p:float(np.cross(edge,p[axes]-clip[i]))*np.sign(orientation);old=polygon;polygon=[];last=old[-1];dl=side(last)
   for p in old:
    d=side(p)
    if (d>=0)!=(dl>=0):polygon.append(last+(p-last)*dl/(dl-d))
    if d>=0:polygon.append(p)
    last,dl=p,d
  return np.asarray(polygon).reshape(-1,3)
 return intersection_points(a,b)

def depth(a,b):
 ea=np.roll(a,-1,axis=0)-a;eb=np.roll(b,-1,axis=0)-b;na=np.cross(ea[0],ea[1]);nb=np.cross(eb[0],eb[1]);axes=np.r_[na[None],nb[None],np.cross(ea[:,None],eb[None]).reshape(-1,3),np.cross(na,ea),np.cross(nb,eb)];length=np.linalg.norm(axes,axis=1);axes=axes[length>1e-12]/length[length>1e-12,None];pa=axes@a.T;pb=axes@b.T;gap=np.maximum(pb.min(1)-pa.max(1),pa.min(1)-pb.max(1));return max(0.,-float(gap.max(initial=0.))) if not len(gap) else max(0.,-float(gap.max()))

def inside(points,history,tolerance):
 if not len(points) or not len(history):return False
 h=np.unique(np.round(history,12),axis=0);centre=h.mean(0);_,s,v=np.linalg.svd(h-centre,full_matrices=True);relative=points-centre
 if not len(s) or s[0]<1e-10:return bool(np.linalg.norm(relative,axis=1).max()<=tolerance)
 if len(s)<2 or s[1]<1e-10:
  along=relative@v[0];source=(h-centre)@v[0];across=relative-along[:,None]*v[0];return bool(np.linalg.norm(across,axis=1).max()<=tolerance and along.min()>=source.min()-tolerance and along.max()<=source.max()+tolerance)
 try:
  hull=ConvexHull(h);return bool(np.max(points@hull.equations[:,:2].T+hull.equations[:,2])<=tolerance)
 except QhullError:return False

class ContactHistory:
 def __init__(self,rest,poses):
  self.rest=rest;self.poses=poses;self.cache={};self.evidence={};self.raw=0;self.inherited=0
  self.references=(rest,*poses)
  self.reference_min=np.stack([p.min(1) for p in self.references]);self.reference_max=np.stack([p.max(1) for p in self.references])
  self.containment_profiles={};self.baseline_checks_skipped=0
  self.source_fingerprint=self.fingerprint(self.references)
 @staticmethod
 def fingerprint(references):
  digest=hashlib.sha256()
  for reference in references:
   value=np.ascontiguousarray(reference);digest.update(str((value.shape,value.dtype.str)).encode());digest.update(memoryview(value).cast('B'))
  return digest.digest()
 def fork_if_matches(self,rest,poses):
  if self.fingerprint(self.references)!=self.source_fingerprint or self.fingerprint((rest,*poses))!=self.source_fingerprint:return None
  child=ContactHistory.__new__(ContactHistory);child.__dict__=self.__dict__.copy()
  child.evidence={};child.raw=0;child.inherited=0;child.baseline_checks_skipped=0
  return child
 def inherited_pair(self,q,a,b):
  key=(int(a),int(b))
  if key not in self.cache:
   history=[[],[]];maximum=0.;samples=[]
   # The padding is deliberately wider than the exact predicate tolerance.
   # This only avoids impossible baseline tests; all surviving pairs still
   # receive the unchanged finite-interior and footprint/depth predicates.
   overlap=np.all(self.reference_min[:,a]<=self.reference_max[:,b]+1e-3,axis=1)&np.all(self.reference_min[:,b]<=self.reference_max[:,a]+1e-3,axis=1)
   self.baseline_checks_skipped+=int((~overlap).sum())
   for pi in np.flatnonzero(overlap):
    pi=int(pi)
    p=self.references[pi]
    if not proper(p[a],p[b]):continue
    points=footprint(p[a],p[b])
    if not len(points):continue
    maximum=max(maximum,depth(p[a],p[b]));samples.append(pi-1)
    for side,f in enumerate([a,b]):history[side].extend([barycentric(x,p[f])[1:] for x in points])
   self.cache[key]=(list(map(np.asarray,history)),maximum,samples)
  history,maximum,samples=self.cache[key]
  if not samples:return False
  points=footprint(q[a],q[b])
  if not len(points):return False
  grid=2*max(uncertainty(q[a]),uncertainty(q[b]));d=depth(q[a],q[b])
  if grid>1e-3 or d>maximum+grid:return False
  if key not in self.containment_profiles:self.containment_profiles[key]=[ContainmentProfile(h) for h in history]
  for side,f in enumerate([a,b]):
   edge=np.linalg.norm(np.roll(q[f],-1,axis=0)-q[f],axis=1).max();doublearea=np.linalg.norm(np.cross(q[f,1]-q[f,0],q[f,2]-q[f,0]));tolerance=2*grid/max(doublearea/max(edge,1e-15),1e-15);bar=np.array([barycentric(x,q[f])[1:] for x in points])
   if not self.containment_profiles[key][side].contains(bar,tolerance):return False
  self.evidence[key]=dict(pair=list(key),baselinePoseIndices=samples,maximumBaselineDepthMm=maximum,candidateDepthMm=d,nativeGridBoundMm=grid,footprintContainedOnBothTriangles=True)
  return True
 def filter(self,q,pairs):
  self.raw+=len(pairs);keep=np.array([not self.inherited_pair(q,int(a),int(b)) for a,b in pairs],bool);self.inherited+=int((~keep).sum());return np.asarray(pairs,int).reshape(-1,2)[keep]
 def report(self):return dict(method='Exact rendered-pair pose history, bounded on both barycentric footprints and depth',rawPairsTested=self.raw,inheritedOccurrences=self.inherited,provenInheritedPairs=len(self.evidence),proofs=list(self.evidence.values()),globalToleranceChanged=False,baselineAabbRejectedTests=self.baseline_checks_skipped,containmentProfilesBuilt=len(self.containment_profiles))


class ContainmentProfile:
 """Precompute only the immutable half of the existing containment predicate."""
 def __init__(self,history):
  self.kind='empty'
  if not len(history):return
  h=np.unique(np.round(history,12),axis=0);self.centre=h.mean(0);_,s,v=np.linalg.svd(h-self.centre,full_matrices=True)
  if not len(s) or s[0]<1e-10:self.kind='point';return
  if len(s)<2 or s[1]<1e-10:
   self.kind='line';self.axis=v[0];along=(h-self.centre)@self.axis;self.minimum=along.min();self.maximum=along.max();return
  try:self.equations=ConvexHull(h).equations;self.kind='polygon'
  except QhullError:pass
 def contains(self,points,tolerance):
  if not len(points) or self.kind=='empty':return False
  if self.kind=='polygon':return bool(np.max(points@self.equations[:,:2].T+self.equations[:,2])<=tolerance)
  relative=points-self.centre
  if self.kind=='point':return bool(np.linalg.norm(relative,axis=1).max()<=tolerance)
  along=relative@self.axis;across=relative-along[:,None]*self.axis
  return bool(np.linalg.norm(across,axis=1).max()<=tolerance and along.min()>=self.minimum-tolerance and along.max()<=self.maximum+tolerance)
