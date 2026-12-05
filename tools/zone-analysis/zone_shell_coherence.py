"""Share a fitting displacement across verified opposite sides of a thin shell.

This is a geometry correspondence, not a mechanical attachment or vertex weld.
Source indices, UVs, weights, offsets and physics ownership stay separate.
"""
import numpy as np
from scipy.spatial import cKDTree
from clean_reference import normals
from zone_solve import polar


def detect(mesh,face_zone,report,tolerance=.75,partial_zone_patches=False):
    p=mesh.get('flatPosition',mesh['position']);t=mesh['triangles'];n=normals(p,t);first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3));valid=first<len(t);first=np.minimum(first,len(t)-1)
    zones=report['zones'];s=np.array([zones[z]['sheet'] for z in face_zone]);skin=np.array([zones[z].get('effectiveModel',zones[z]['model'])=='skin' for z in face_zone]);vs=s[first];material=mesh.get('sourceMaterial',np.zeros(len(t),int))[mesh['sourceFace']] if 'sourceMaterial' in mesh else np.zeros(len(t),int)
    area={}
    for z in zones:area[z['sheet']]=area.get(z['sheet'],0.)+z.get('areaMm2',0.)
    corner=np.argmax(t[first]==np.arange(len(p))[:,None],axis=1);w=mesh['weights'][first,corner] if 'weights' in mesh else np.ones((len(p),1));choice=np.full(len(p),-1,int);tree=cKDTree(p)
    for start in range(0,len(p),512):
        ids=np.arange(start,min(start+512,len(p)));distance,other=tree.query(p[ids],k=min(16,len(p)));distance=np.asarray(distance).reshape(len(ids),-1);other=np.asarray(other).reshape(len(ids),-1)
        ratio=np.array([[area.get(int(vs[v]),1.)/max(area.get(int(vs[u]),1.),1e-9) for u in row] for v,row in zip(ids,other)])
        okay=(distance<tolerance)&(vs[ids,None]!=vs[other])&(~skin[first[ids,None]])&(~skin[first[other]])&(material[first[ids,None]]==material[first[other]])&(np.einsum('nj,nkj->nk',n[ids],n[other])<-.8)&(np.abs(w[ids,None]-w[other]).sum(2)<.05)&(ratio>.7)&(ratio<1.4)&valid[ids,None]&valid[other]
        score=np.where(okay,distance,np.inf);k=score.argmin(1);good=np.isfinite(score[np.arange(len(ids)),k]);choice[ids[good]]=other[np.arange(len(ids))[good],k[good]]
    possible=[(i,int(j)) for i,j in enumerate(choice) if j>i and choice[j]==i];groups={}
    for a,b in possible:groups.setdefault(tuple(sorted((int(vs[a]),int(vs[b])))),[]).append((a,b))
    accepted=[];evidence=[]
    for pair,rows in groups.items():
        ids=np.unique(rows);coverage=[float(np.isin(np.flatnonzero(vs==side),ids).mean()) for side in pair]
        if min(coverage)<.65:continue
        accepted.extend(rows);evidence.append(dict(sheets=list(pair),coverage=coverage,pairs=len(rows),maximumRestDistanceMm=tolerance,oppositeNormals=True,compatibleAuthoredRig=True))
    # A lining can share one source sheet with the bodice while its outer side
    # is a separate sheet. Whole-sheet area/coverage then hides a genuine pair.
    # Recover only near-coincident, opposite, identically rigged zone patches;
    # proximity alone still cannot couple independent garment layers.
    if not partial_zone_patches:return np.asarray(accepted,int).reshape(-1,2),evidence
    occupied=np.zeros(len(p),bool)
    if accepted:occupied[np.unique(accepted)]=True
    vz=face_zone[first];choice=np.full(len(p),-1,int)
    for start in range(0,len(p),512):
        ids=np.arange(start,min(start+512,len(p)));distance,other=tree.query(p[ids],k=min(16,len(p)));distance=np.asarray(distance).reshape(len(ids),-1);other=np.asarray(other).reshape(len(ids),-1)
        okay=(distance<.01)&(vs[ids,None]!=vs[other])&(vz[ids,None]!=vz[other])&(~skin[first[ids,None]])&(~skin[first[other]])&(material[first[ids,None]]==material[first[other]])&(np.einsum('nj,nkj->nk',n[ids],n[other])<-.98)&(np.abs(w[ids,None]-w[other]).sum(2)<.005)&(~occupied[ids,None])&(~occupied[other])&valid[ids,None]&valid[other]
        score=np.where(okay,distance,np.inf);k=score.argmin(1);good=np.isfinite(score[np.arange(len(ids)),k]);choice[ids[good]]=other[np.arange(len(ids))[good],k[good]]
    local={}
    for a,b in enumerate(choice):
        if b>a and choice[b]==a:local.setdefault(tuple(sorted((int(vz[a]),int(vz[b])))),[]).append((a,int(b)))
    for pair,rows in local.items():
        ids=np.unique(rows);coverage=[float(np.isin(np.flatnonzero(vz==side),ids).mean()) for side in pair]
        if len(rows)<24 or min(coverage)<.5 or max(coverage)<.9:continue
        accepted.extend(rows);sheets=sorted(set(int(vs[v]) for v in ids))
        evidence.append(dict(sheets=sheets,zones=list(pair),coverage=coverage,pairs=len(rows),maximumRestDistanceMm=.01,oppositeNormals=True,compatibleAuthoredRig=True,partialSheetPatch=True))
    return np.asarray(accepted,int).reshape(-1,2),evidence


def conform(p,q,rotation,pairs,fixed,triangles=None,reference_normals=None):
    out=q.copy();maximum=0.;conflict=0.
    for a,b in pairs:
        centre=(p[a]+p[b])/2;R=polar((rotation[a]+rotation[b])/2);offset=(p[[a,b]]-centre)@R.T;target=q[[a,b]].mean(0)
        known=fixed[[a,b]]
        if known.any():
            estimates=q[[a,b]][known]-offset[known];target=estimates.mean(0);conflict=max(conflict,float(np.linalg.norm(estimates-target,axis=1).max(initial=0)))
        desired=target+offset;take=~known;maximum=max(maximum,float(np.linalg.norm(desired[take]-out[[a,b]][take],axis=1).max(initial=0)));out[np.array([a,b])[take]]=desired[take]
    scale=np.ones(len(q));limited=0
    if triangles is not None and reference_normals is not None:
        t=triangles;reference=np.asarray(reference_normals);cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
        initial=np.sum(cross(q)*reference,axis=1);valid=initial>1e-12;delta=out-q
        for _ in range(24):
            out=q+scale[:,None]*delta;area=np.sum(cross(out)*reference,axis=1);bad=valid&(area<=1e-4*initial)
            if not bad.any():break
            ids=np.unique(t[bad]);scale[ids]*=.5
            if len(pairs):
                coupled=np.minimum(scale[pairs[:,0]],scale[pairs[:,1]]);scale[pairs[:,0]]=coupled;scale[pairs[:,1]]=coupled
        else:
            # The unchanged support solve is the feasible fallback. Do not
            # accept a pair-coherence proposal that reverses a source face.
            scale[:]=0.;out=q.copy()
        limited=int(((scale<1)&(np.linalg.norm(delta,axis=1)>1e-9)).sum())
    maximum=float(np.linalg.norm(out-q,axis=1).max(initial=0))
    return out,dict(pairs=len(pairs),maximumCorrectionMm=maximum,protectedDisagreementMm=conflict,orientationLimitedVertices=limited,minimumStepScale=float(scale.min(initial=1.)),geometryWelded=False,physicsAttachmentInferred=False)


