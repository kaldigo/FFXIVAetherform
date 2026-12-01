"""Resolve applied layers and limb continuations against garment carriers."""
import numpy as np
from compare_af_bases import closest_surface


def continuation_geometry(points,samples,contact,parent_points):
    """A limb continuation needs a surrounding rim, not just a nearby corner."""
    q=parent_points-parent_points.mean(0);_,vectors=np.linalg.eigh(q.T@q);axis=vectors[:,-1]
    radii=points-parent_points.mean(0);radii-=np.outer(radii@axis,axis)
    rim=samples[contact]-parent_points.mean(0);rim-=np.outer(rim@axis,axis)
    helper=np.eye(3)[np.argmin(np.abs(axis))];a=np.cross(axis,helper);a/=np.linalg.norm(a);b=np.cross(axis,a)
    angle=np.sort(np.mod(np.arctan2(rim@b,rim@a),2*np.pi))
    coverage=float(2*np.pi-np.diff(np.r_[angle,angle[0]+2*np.pi]).max()) if len(angle)>2 else 0.
    ratio=float(np.median(np.linalg.norm(radii,axis=1))/max(np.median(np.linalg.norm(rim,axis=1)),1.)) if len(rim) else float('inf')
    return coverage>2.5 and ratio<1.4,dict(rimAngularCoverageRadians=coverage,radialRatio=ratio)


def resolve(source,surface,zones,labels):
    tri=source.position[source.triangles];limb=np.array([n.startswith(('j_ude','j_te','n_hhiji','n_hiji','n_hkata','n_hte','j_asi','j_sune','n_hiza')) for n in source.bone_names])
    geometry=[]
    for zone in zones:
        f=np.asarray(zone['sourceFaces']);p=source.position[np.unique(source.triangles[f])];span=float(2*np.linalg.norm(p-p.mean(0),axis=1).max(initial=0));geometry.append((f,p,span))
    # Model partitions must not fragment the evidence for one physical cuff.
    # Sharing is allowed only within a recovered sheet with consistent limb rig.
    sheet_geometry={}
    for sheet in {z['sheet'] for z in zones}:
        members=[z for z in zones if z['sheet']==sheet and z['model']!='skin']
        if len(members)<2:continue
        f=np.concatenate([geometry[z['id']][0] for z in members]);rig=source.weights[f]
        mean=np.average(rig,axis=0,weights=np.maximum(surface['area'][f],1e-12))
        if mean[limb].sum()<=.75 or np.max(np.abs(rig-mean).sum(1))>.2:continue
        p=source.position[np.unique(source.triangles[f])];span=float(2*np.linalg.norm(p-p.mean(0),axis=1).max(initial=0))
        sheet_geometry[sheet]=(f,p,span)
    records=[]
    for child in sorted(zones,key=lambda z:-z['areaMm2']):
        if child['model']=='skin' or child['models'].get('structuralShape',{}).get('encirclingWrap'):continue
        f,p,span=geometry[child['id']];samples=np.r_[p,tri[f].mean(1)]
        if len(samples)>128:samples=samples[np.linspace(0,len(samples)-1,128).astype(int)]
        tolerance=float(np.clip(.07*span,4.,8.));candidates=[]
        for parent in zones:
            if parent['model']=='skin' or parent['sheet']==child['sheet'] or parent['areaMm2']<2*child['areaMm2']:continue
            pf,pp,pspan=geometry[parent['id']]
            if span>pspan*.9:continue
            lower=np.maximum(np.maximum(pp.min(0)-p.max(0),p.min(0)-pp.max(0)),0)
            if np.linalg.norm(lower)>tolerance:continue
            distance,hit,bary=closest_surface(samples,tri[pf]);contact=distance<tolerance;fraction=float(contact.mean());median=float(np.median(distance));p90=float(np.percentile(distance,90))
            parent_rig=float(source.weights[pf[hit[contact]]][:,limb].sum(1).mean()) if contact.any() else 0.
            child_rig=float(np.average(source.weights[f][:,limb].sum(1),weights=np.maximum(surface['area'][f],1e-12)))
            full=fraction>=.8 and p90<=1.3*tolerance
            continuation=child_rig>.75 and parent_rig>.75 and fraction>.12 and parent.get('effectiveModel',parent['model']) in ('body-relative','articulated-shell')
            continuation_evidence={};scope='zone'
            if continuation:
                continuation,continuation_evidence=continuation_geometry(p,samples,contact,pp)
            if not continuation and child_rig>.75 and parent.get('effectiveModel',parent['model']) in ('body-relative','articulated-shell') and child['sheet'] in sheet_geometry:
                sf,sp,sspan=sheet_geometry[child['sheet']]
                if parent['areaMm2']>=2*surface['area'][sf].sum() and sspan<=.9*pspan:
                    ss=np.r_[sp,tri[sf].mean(1)]
                    if len(ss)>128:ss=ss[np.linspace(0,len(ss)-1,128).astype(int)]
                    st=float(np.clip(.07*sspan,4.,8.));sd,sh,_=closest_surface(ss,tri[pf]);sc=sd<st
                    sr=float(source.weights[pf[sh[sc]]][:,limb].sum(1).mean()) if sc.any() else 0.
                    if sc.mean()>.12 and sr>.75:
                        continuation,continuation_evidence=continuation_geometry(sp,ss,sc,pp)
                        scope='rig-consistent-physical-sheet'
                        continuation_evidence.update(sourceFaces=sf.tolist(),contactFraction=float(sc.mean()),toleranceMm=st)
            if not full and not continuation:continue
            points=samples[contact];host=np.einsum('ni,nij->nj',bary[contact],tri[pf[hit[contact]]])
            confidence=float(min(.95,.65+.25*fraction)) if full else float(min(.85,.55+.3*fraction))
            feature=dict(kind='applied-carrier' if full else 'articulated-continuation',child=child['id'],carrier=parent['id'],confidence=confidence,contactFraction=fraction,medianGapMm=median,p90GapMm=p90,toleranceMm=tolerance,points=points.tolist(),hostPoints=host.tolist(),hostFaces=pf[hit[contact]].tolist(),evidence=['larger independent garment surface','exact surface projection','distributed contact' if full else 'shared articulated rig and contact rim'],provesMechanicalFastening=False)
            if not full:feature.update(continuationScope=scope,continuationGeometry=continuation_evidence)
            score=median/tolerance+.4*(1-fraction);candidates.append((score,-parent['areaMm2'],parent,feature))
        if not candidates:continue
        candidates.sort(key=lambda c:(c[0],c[1],c[2]['id']));_,_,parent,feature=candidates[0]
        feature['id']=len(records);records.append(feature)
        child['independentModel']=child['model'];child['model']='carrier-relative';child['effectiveModel']=parent.get('effectiveModel',parent['model']);child['carrier']=dict(zone=parent['id'],feature=feature['id'],kind=feature['kind'],confidence=feature['confidence'])
        child['proposalProbes']=child['probes'];child['probes']={};child['probeScope']='carrier source relationship only; carrier deformation is not yet integrated'
        child['uncertain']=feature['confidence']<.75
    return records,dict(resolved=len(records),acyclic=True,ordering='strictly greater carrier area',mechanicalFasteningsInferred=False)
