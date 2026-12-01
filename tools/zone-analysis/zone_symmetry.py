"""Geometry-verified bilateral evidence; unmatched construction stays independent."""
import numpy as np
from scipy.spatial import cKDTree
from compare_af_bases import point_triangle

MODES={'body-relative':0,'supported-sheet':1,'articulated-shell':2,'skin':3}


def balanced_disagreement(a,b,weight):
    """Large bodices must not dilute symmetry evidence for a small sleeve."""
    mismatch=a!=b;terms=[]
    for mode in np.unique(np.r_[a,b]):
        if mode<0 or mode==MODES['skin']:continue
        present=(a==mode)|(b==mode);mass=weight[present].sum()
        if mass>0:terms.append(float(weight[present&mismatch].sum()/mass))
    return float(np.mean(terms)) if terms else 0.


def detect(source,surface,context):
    normal=context['a'];origin=context['origin'];tri=source.position[source.triangles];centre=tri.mean(1);side=(centre-origin)@normal
    reflected=centre-2*side[:,None]*normal;nr=surface['normal']-2*(surface['normal']@normal)[:,None]*normal
    _,ids=cKDTree(centre).query(reflected,k=min(16,len(tri)))
    if ids.ndim==1:ids=ids[:,None]
    mirror=[]
    for name in source.bone_names:
        opposite=name[:-2]+('_r' if name.endswith('_l') else '_l') if name.endswith(('_l','_r')) else name
        mirror.append(source.bone_names.index(opposite) if opposite in source.bone_names else source.bone_names.index(name))
    wm=source.weights[:,mirror];distance,_=point_triangle(reflected[:,None],tri[ids]);dot=np.einsum('ni,nki->nk',nr,surface['normal'][ids]);rig=np.abs(wm[:,None]-source.weights[ids]).sum(2)
    edge=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).mean(1);tol=np.clip(.08*edge,.5,4.)
    valid=(side[:,None]*side[ids]<0)&(source.skin[:,None]==source.skin[ids])&(source.material[:,None]==source.material[ids])&(dot>.65)&(rig<.5)&(distance<tol[:,None])
    sheet_area=np.zeros(len(tri))
    for faces in surface['sheets']:sheet_area[faces]=surface['area'][faces].sum()
    ratio=sheet_area[:,None]/np.maximum(sheet_area[ids],1e-12);valid&=(ratio>.25)&(ratio<4.)
    # Surface distance alone ties on neighbouring coplanar triangles. Prefer
    # the corresponding reflected face centre instead of an arbitrary nearby
    # face, which can sit on the other side of a valid behaviour boundary.
    centre_distance=np.linalg.norm(centre[ids]-reflected[:,None],axis=2)/np.maximum(.5*(edge[:,None]+edge[ids]),1e-9)
    costs=np.where(valid,distance/tol[:,None]+.4*(1-dot)+.5*rig+.35*centre_distance,np.inf);choice=costs.argmin(1);pairs={}
    for f in np.flatnonzero(np.isfinite(costs[np.arange(len(tri)),choice])&surface['active']):
        g=int(ids[f,choice[f]])
        if not surface['active'][g]:continue
        key=tuple(sorted((int(f),g)));confidence=float(np.clip(1-.35*costs[f,choice[f]],.5,1.));pairs[key]=max(pairs.get(key,0),confidence)
    return [(a,b,c) for (a,b),c in sorted(pairs.items())],dict(planeNormal=normal.tolist(),planeOrigin=origin.tolist(),matchedFacePairs=len(pairs),unmatchedFaces=int(len(source.triangles)-len(set(f for pair in pairs for f in pair))),evidence=['reflected source geometry','compatible geometric normals','mirrored source rig weights','same source material','compatible physical sheet scale'],forcedGlobalSymmetry=False)


def shared_scalar(values,pairs,area):
    """A shared feature is proposal evidence, not a forced final behaviour."""
    parent=np.arange(len(values))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    for a,b,_ in pairs:
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    labels=np.array([root(i) for i in range(len(values))]);mass=np.bincount(labels,weights=area,minlength=len(values));total=np.bincount(labels,weights=area*values,minlength=len(values))
    return total[labels]/np.maximum(mass[labels],1e-12)


def choose(source,surface,work,pairs):
    state=np.full(len(source.triangles),3,int);selected={}
    for row in work:
        if not row.get('candidates'):continue
        selected[row['sheet']]=0
        for candidate in row['candidates']:
            codes=np.full(len(source.triangles),-1,int)
            for faces,_,scores in candidate[1]:codes[faces]=MODES[scores['selected']]
            candidate.append(codes)
        state[row['faces']]=row['candidates'][0][4][row['faces']]
    if not pairs:return selected,dict(changedSheets=0,disagreementAreaFractionBefore=0.,disagreementAreaFractionAfter=0.)
    p=np.array([(a,b) for a,b,_ in pairs],int);weight=np.array([c for _,_,c in pairs])*np.minimum(surface['area'][p[:,0]],surface['area'][p[:,1]])
    def disagreement():return float(np.sum(weight*(state[p[:,0]]!=state[p[:,1]]))/max(weight.sum(),1e-12))
    before=disagreement();changes=0
    for _ in range(20):
        changed=False
        for row in work:
            if not row.get('candidates'):continue
            faces=row['faces'];inside=np.zeros(len(state),bool);inside[faces]=True;touch=inside[p].any(1)
            if not touch.any():continue
            pp=p[touch];ww=weight[touch];scores=[]
            for i,candidate in enumerate(row['candidates']):
                a=state[pp[:,0]].copy();b=state[pp[:,1]].copy();own_a=inside[pp[:,0]];own_b=inside[pp[:,1]];a[own_a]=candidate[4][pp[own_a,0]];b[own_b]=candidate[4][pp[own_b,1]]
                scores.append(candidate[0]+.6*balanced_disagreement(a,b,ww))
            best=int(np.argmin(scores));old=selected[row['sheet']]
            if scores[best]<scores[old]-1e-9:
                selected[row['sheet']]=best;state[faces]=row['candidates'][best][4][faces];changed=True;changes+=1
        if not changed:break
    return selected,dict(changedSheets=sum(i!=0 for i in selected.values()),coordinateUpdates=changes,disagreementAreaFractionBefore=before,disagreementAreaFractionAfter=disagreement(),selectionCoupling='model-balanced verified area')


def audit_effective(zones,labels,pairs,surface):
    if not pairs:return dict(disagreementAreaFraction=0.,matchedAreaFraction=0.)
    p=np.array([(a,b) for a,b,_ in pairs],int);weight=np.array([c for _,_,c in pairs])*np.minimum(surface['area'][p[:,0]],surface['area'][p[:,1]])
    modes=np.array([z.get('effectiveModel',z['model']) for z in zones]);effective=modes[np.maximum(labels,0)]
    return dict(disagreementAreaFraction=float(np.sum(weight*(effective[p[:,0]]!=effective[p[:,1]]))/max(weight.sum(),1e-12)),matchedAreaFraction=float(surface['area'][np.unique(p)].sum()/max(surface['area'].sum(),1e-12)))
