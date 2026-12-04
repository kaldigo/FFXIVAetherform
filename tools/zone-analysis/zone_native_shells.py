"""Recognize two-sided shells from native triangles, before density/scaffold drift.

This is fitting correspondence evidence, never a weld or physics attachment.
"""
import itertools
import numpy as np
from scipy.spatial import cKDTree

def detect(mesh,report,tolerance=.01):
    required=('sourcePosition','sourceWeights','sourceMaterial')
    if any(k not in mesh for k in required):return None
    p=mesh['sourcePosition'];w=mesh['sourceWeights'];material=mesh['sourceMaterial'];count=len(p)
    skin=np.ones(count,bool);active=np.zeros(count,bool);sheet=np.full(count,-1,int)
    for zone in report['zones']:
        ids=np.asarray(zone['sourceFaces'],int);skin[ids]=zone.get('effectiveModel',zone['model'])=='skin';active[ids]=True;sheet[ids]=zone.get('sheet',-1)
    n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);length=np.linalg.norm(n,axis=1);active&=(~skin)&(length>1e-10);n/=np.maximum(length[:,None],1e-20)
    ids=np.flatnonzero(active);centre=p.mean(1);tree=cKDTree(centre[ids]);choices={};permutations=list(itertools.permutations(range(3)))
    for a,near in zip(ids,tree.query_ball_point(centre[ids],tolerance)):
        found=[]
        for b in ids[np.asarray(near,int)]:
            if a==b or material[a]!=material[b] or n[a]@n[b]>-.9999:continue
            for order in permutations:
                order=np.asarray(order,int)
                if np.linalg.norm(p[a]-p[b,order],axis=1).max()>tolerance:continue
                if np.abs(w[a]-w[b,order]).sum(1).max()>1e-4:continue
                found.append(int(b));break
        if len(found)==1:choices[int(a)]=found[0]
    partner=np.full(count,-1,int)
    for a,b in choices.items():
        if choices.get(b)==a:partner[a]=b
    return dict(partner=partner,sourcePosition=p,sourceNormal=n,sourceSheet=sheet,toleranceMm=tolerance,pairedNativeFaces=int((partner>=0).sum()),rigToleranceL1=1e-4,geometryOnly=True,physicsAttachmentInferred=False)

def counterpart_contact(evidence,a,b):
    if evidence is None:return False
    partner=evidence['partner'];pa,pb=int(partner[a]),int(partner[b])
    if pa<0 or pb<0:return False
    if pa==b:return True
    sheet=evidence['sourceSheet']
    if min(sheet[a],sheet[b],sheet[pa],sheet[pb])>=0:
        if sheet[a]!=sheet[pb] or sheet[b]!=sheet[pa]:return False
        # Front/back faces can belong to one connected sheet at a free rim.
        # Verified native partners and shared counterpart edges still prove
        # shell adjacency; require opposite normals within that same sheet.
        if sheet[a]==sheet[b] and float(evidence['sourceNormal'][a]@evidence['sourceNormal'][b])>=-.8:return False
    elif float(evidence['sourceNormal'][a]@evidence['sourceNormal'][b])>=-.8:return False
    # A refined chord may meet a neighbouring chord across a native shell edge.
    # Unrelated regions of the same shell are deliberately not exempted.
    p=evidence['sourcePosition'];distance=np.linalg.norm(p[a,:,None]-p[pb,None,:],axis=2)
    return bool((distance.min(1)<=evidence['toleranceMm']).sum()>=2 and (distance.min(0)<=evidence['toleranceMm']).sum()>=2)

def summary(evidence):
    return {k:v for k,v in evidence.items() if k not in ('partner','sourcePosition','sourceNormal','sourceSheet')}
