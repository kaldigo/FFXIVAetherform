"""Verified source symmetry shares hanging drivers, never source geometry."""
import numpy as np
from zone_surfaces import Source
from zone_symmetry import detect


def support_pairs(mesh,report):
    if 'symmetry' not in report or 'sourcePosition' not in mesh:return []
    tri=mesh['sourcePosition'];count=len(tri);labels=np.full(count,-1,int);skin=np.zeros(count,bool);sheets={}
    for z in report['zones']:
        f=np.asarray(z['sourceFaces'],int);labels[f]=z['id'];skin[f]=z.get('effectiveModel',z['model'])=='skin';sheets.setdefault(z['sheet'],[]).extend(f.tolist())
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(n,axis=1)/2;n/=np.maximum(2*area[:,None],1e-12)
    source=Source(tri.reshape(-1,3),np.arange(3*count).reshape(-1,3),mesh['sourceWeights'].mean(1),mesh['sourceMesh'],np.arange(count)*3,skin,np.asarray(mesh['sourceMaterial']).astype(str),list(map(str,mesh['boneNames'])))
    surface=dict(normal=n,area=area,active=area>1e-10,sheets=[np.array(f,int) for f in sheets.values()]);plane=report['symmetry']
    pairs,_=detect(source,surface,dict(a=np.asarray(plane['planeNormal']),origin=np.asarray(plane['planeOrigin'])))
    groups={};zones=report['zones']
    for a,b,c in pairs:
        za,zb=int(labels[a]),int(labels[b])
        if za==zb or min(za,zb)<0 or zones[za]['model']!='supported-sheet' or zones[zb]['model']!='supported-sheet':continue
        key=tuple(sorted((za,zb)));groups.setdefault(key,set()).update([a,b])
    candidates=[]
    for (a,b),faces in groups.items():
        coverage=[float(area[[f for f in faces if labels[f]==z]].sum()/max(area[zones[z]['sourceFaces']].sum(),1e-12)) for z in (a,b)]
        if min(coverage)>=.75:candidates.append((min(coverage),a,b,coverage))
    result=[];used=set()
    for score,a,b,coverage in sorted(candidates,reverse=True):
        if a in used or b in used:continue
        used.update([a,b]);result.append(dict(zones=[a,b],coverage=coverage,geometryAndRigVerified=True))
    return result
