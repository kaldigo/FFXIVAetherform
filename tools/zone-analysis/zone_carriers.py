"""Resolve applied layers and limb continuations against garment carriers."""
import numpy as np
from compare_af_bases import closest_surface


def resolve(source,surface,zones,labels):
    tri=source.position[source.triangles];limb=np.array([n.startswith(('j_ude','j_te','n_hhiji','n_hiji','n_hkata','n_hte','j_asi','j_sune','n_hiza')) for n in source.bone_names])
    geometry=[]
    for zone in zones:
        f=np.asarray(zone['sourceFaces']);p=source.position[np.unique(source.triangles[f])];span=float(2*np.linalg.norm(p-p.mean(0),axis=1).max(initial=0));geometry.append((f,p,span))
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
            if continuation:
                q=pp-pp.mean(0);_,vectors=np.linalg.eigh(q.T@q);axis=vectors[:,-1]
                radii=p-pp.mean(0);radii-=np.outer(radii@axis,axis);contact_radii=samples[contact]-pp.mean(0);contact_radii-=np.outer(contact_radii@axis,axis)
                radius=float(np.median(np.linalg.norm(radii,axis=1)));rim_radius=float(np.median(np.linalg.norm(contact_radii,axis=1)))
                _,_,basis=np.linalg.svd(np.r_[axis[None],np.eye(3)]);a=basis[-1];a-=axis*(a@axis);a/=max(np.linalg.norm(a),1e-9);b=np.cross(axis,a)
                angle=np.sort(np.mod(np.arctan2(contact_radii@b,contact_radii@a),2*np.pi));coverage=float(2*np.pi-np.diff(np.r_[angle,angle[0]+2*np.pi]).max()) if len(angle)>2 else 0.
                continuation=coverage>2.5 and radius<1.4*max(rim_radius,1.)
            if not full and not continuation:continue
            points=samples[contact];host=np.einsum('ni,nij->nj',bary[contact],tri[pf[hit[contact]]])
            confidence=float(min(.95,.65+.25*fraction)) if full else float(min(.85,.55+.3*fraction))
            feature=dict(kind='applied-carrier' if full else 'articulated-continuation',child=child['id'],carrier=parent['id'],confidence=confidence,contactFraction=fraction,medianGapMm=median,p90GapMm=p90,toleranceMm=tolerance,points=points.tolist(),hostPoints=host.tolist(),hostFaces=pf[hit[contact]].tolist(),evidence=['larger independent garment surface','exact surface projection','distributed contact' if full else 'shared articulated rig and contact rim'],provesMechanicalFastening=False)
            score=median/tolerance+.4*(1-fraction);candidates.append((score,-parent['areaMm2'],parent,feature))
        if not candidates:continue
        candidates.sort(key=lambda c:(c[0],c[1],c[2]['id']));_,_,parent,feature=candidates[0]
        feature['id']=len(records);records.append(feature)
        child['independentModel']=child['model'];child['model']='carrier-relative';child['effectiveModel']=parent.get('effectiveModel',parent['model']);child['carrier']=dict(zone=parent['id'],feature=feature['id'],kind=feature['kind'],confidence=feature['confidence'])
        child['proposalProbes']=child['probes'];child['probes']={};child['probeScope']='carrier source relationship only; carrier deformation is not yet integrated'
        child['uncertain']=feature['confidence']<.75
    return records,dict(resolved=len(records),acyclic=True,ordering='strictly greater carrier area',mechanicalFasteningsInferred=False)
