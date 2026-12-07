"""Resolve applied layers and limb continuations against garment carriers."""
import numpy as np
from compare_af_bases import closest_surface


def prefer_garment_support(garment_distance,body_distance):
    """A soft driver needs a clear advantage over the naked-body alternative."""
    garment_distance=np.asarray(garment_distance,float);body_distance=np.asarray(body_distance,float)
    valid=garment_distance.shape==body_distance.shape and garment_distance.ndim==1 and len(garment_distance)>0
    if not valid or not np.isfinite(garment_distance).all() or not np.isfinite(body_distance).all() or np.any(body_distance<=1e-6):return False
    confidence=.65+.25*float(np.mean(1-garment_distance/body_distance))
    return bool(np.all(garment_distance<body_distance) and confidence>=.75)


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


def resolve(source,surface,zones,labels,body_triangles=None):
    from zone_rig import bone_families
    tri=source.position[source.triangles];limb=bone_families(source.bone_names)['limb']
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
        tolerance=float(np.clip(.07*span,4.,8.));candidates=[];fallback_candidates=[]
        roots=np.asarray(child.get('support',{}).get('vertices',[]),int);root_points=source.position[roots]
        root_rig=[]
        for vertex in roots:
            incident=f[np.any(surface['triangles'][f]==vertex,axis=1)]
            root_rig.append(source.weights[incident].mean(0) if len(incident) else source.weights[f].mean(0))
        root_rig=np.asarray(root_rig)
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
            if child['model']=='supported-sheet' and (child['models'].get('sparseSourceConstruction') or child['models'].get('structuralShape',{}).get('sparseAccessory')):full=False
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
            root_supported=False;root_evidence={};root_kind=None;garment_relative_roots=False
            parent_mode=parent.get('effectiveModel',parent['model']);descriptor=child['models'].get('structuralShape',{})
            narrow_limb=child_rig>.75 and descriptor.get('panelAspect',0)>2.5 and descriptor.get('normalCoherence',0)>.85
            root_span=len(roots)>=2 and np.linalg.norm(np.ptp(root_points,axis=0))>1.
            supported_on_fitted_cloth=body_triangles is not None and child['model']=='supported-sheet' and parent_mode in ('body-relative','articulated-shell') and fraction>.12
            classic_root_parent=parent_mode=='supported-sheet' or (narrow_limb and parent_mode in ('body-relative','articulated-shell'))
            if root_span and (classic_root_parent or supported_on_fitted_cloth):
                rd,rhit,rb=closest_surface(root_points,tri[pf]);rig_error=float(np.abs(root_rig-source.weights[pf[rhit]]).sum(1).mean())
                root_supported=bool(classic_root_parent and np.median(rd)<=tolerance and rd.max()<=1.3*tolerance and rig_error<.5)
                if supported_on_fitted_cloth and not root_supported and not full and not continuation:
                    body_distance,_,_=closest_surface(root_points,body_triangles)
                    garment_relative_roots=prefer_garment_support(rd,body_distance)
                    root_supported=garment_relative_roots
                if root_supported:
                    root_kind='articulated-trim' if narrow_limb and parent_mode!='supported-sheet' else 'supported-detail'
                    root_evidence=dict(maximumGapMm=float(rd.max()),medianGapMm=float(np.median(rd)),meanRigDifference=rig_error,vertices=roots.tolist())
                    if garment_relative_roots:
                        root_evidence.update(sourceBodyGapMm=body_distance.tolist(),garmentGapMm=rd.tolist(),driverOnly=True,independentMovementRetained=True)
            if not full and not continuation and not root_supported:continue
            points=samples[contact];host=np.einsum('ni,nij->nj',bary[contact],tri[pf[hit[contact]]])
            confidence=float(min(.95,.65+.25*fraction)) if full else float(min(.85,.55+.3*fraction))
            if full or continuation:
                feature=dict(kind='applied-carrier' if full else 'articulated-continuation',child=child['id'],carrier=parent['id'],confidence=confidence,contactFraction=fraction,medianGapMm=median,p90GapMm=p90,toleranceMm=tolerance,points=points.tolist(),hostPoints=host.tolist(),hostFaces=pf[hit[contact]].tolist(),evidence=['larger independent garment surface','exact surface projection','distributed contact' if full else 'shared articulated rig and contact rim'],provesMechanicalFastening=False)
                if not full:feature.update(continuationScope=scope,continuationGeometry=continuation_evidence)
                score=median/tolerance+.4*(1-fraction);candidates.append((score,-parent['areaMm2'],parent,feature))
            if root_supported:
                confidence=float(.65+.25*np.mean(1-rd/body_distance)) if garment_relative_roots else float(.85-.3*rig_error)
                evidence=['complete support curve nearer garment than naked body','distributed source garment proximity','static driver only; independent movement retained'] if garment_relative_roots else ['complete support curve near garment carrier','compatible source rig at support','free surface clearance does not determine attachment']
                root_feature=dict(kind=root_kind,child=child['id'],carrier=parent['id'],confidence=confidence,rootEvidence=root_evidence,points=root_points.tolist(),hostPoints=np.einsum('ni,nij->nj',rb,tri[pf[rhit]]).tolist(),hostFaces=pf[rhit].tolist(),evidence=evidence,provesMechanicalFastening=False)
                score=float(np.mean(rd/body_distance)) if garment_relative_roots else float(np.median(rd))/tolerance+.4*rig_error
                (fallback_candidates if garment_relative_roots else candidates).append((score,-parent['areaMm2'],parent,root_feature))
        if not candidates:candidates=fallback_candidates
        if not candidates:continue
        candidates.sort(key=lambda c:(c[0],c[1],c[2]['id']));_,_,parent,feature=candidates[0]
        feature['id']=len(records);records.append(feature)
        child['independentModel']=child['model'];child['model']='carrier-relative'
        child['effectiveModel']=child['independentModel'] if feature.get('rootEvidence',{}).get('driverOnly') else parent.get('effectiveModel',parent['model'])
        child['carrier']=dict(zone=parent['id'],feature=feature['id'],kind=feature['kind'],confidence=feature['confidence'])
        if feature['kind'] in ('supported-detail','articulated-trim'):
            child['carrier']['actsOn']='support-curve';child['carrier']['retainFreeSurfaceOffsets']=True
        child['proposalProbes']=child['probes'];child['probes']={};child['probeScope']='carrier source relationship only; carrier deformation is not yet integrated'
        child['uncertain']=feature['confidence']<.75
    return records,dict(resolved=len(records),acyclic=True,ordering='strictly greater carrier area',mechanicalFasteningsInferred=False)
