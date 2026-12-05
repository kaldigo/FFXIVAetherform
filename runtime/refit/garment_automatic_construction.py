"""Derive hanging domains from source construction evidence for any garment."""
import json
from pathlib import Path
import numpy as np
from garment_analysis import digest
from garment_deformation import classify_with_policy,select_domain
from transfer_support_analysis import transfer,components


def build_policy(source_path,control_path,spec,output):
    spec=dict(spec)
    if not spec.get('denseSource'):
        summary=json.loads((Path(spec['compiled'])/'summary.json').read_text());bound=[(p,h) for p,h in summary['inputHashes'].items() if p.endswith('-dense-input.npz')]
        if len(bound)!=1:raise ValueError('Construction analysis must identify its exact density source')
        path,sha=bound[0]
        if digest(path)!=sha:raise ValueError('Compiled construction density source changed')
        spec['denseSource']=path
    out=Path(output);out.mkdir(parents=True,exist_ok=True);s=np.load(source_path);c=np.load(control_path);lineage=out/'source-lineage.npz'
    np.savez_compressed(lineage,**{k:s[k] for k in ['sourcePosition','sourceMesh','sourceModelHash']},**{k:c[k] for k in ['sourceFace','sourceBarycentric']})
    data,replay=transfer(lineage,spec['compiled'],spec['denseSource'])
    if replay['unmappedFaces']:raise ValueError('Automatic construction has unmapped source faces')
    parts=json.loads(Path(spec['parts']).read_text())['parts'] if spec.get('parts') and Path(spec['parts']).exists() else []
    roles={int(p['id']):p['role'] for p in parts};hanging=sorted(r for r,role in roles.items() if role=='hanging panel')
    policy=dict(schema=2,classification='source-construction-all-domains-v1',compiled=spec['compiled'],denseSource=spec['denseSource'],hangingSourceRegions=hanging,supportDomains=[])
    rigid_regions=[r for r,role in roles.items() if role in ('armor-driven guard','plate-shaped part')];parent=c['sourceFace'];total=np.bincount(parent,minlength=len(s['sourcePosition']));rigid=np.bincount(parent,weights=np.isin(data['sourceRegion'],rigid_regions),minlength=len(total));policy['rigidNativeFaces']=np.flatnonzero((total>0)&(rigid==total)).tolist()
    if hanging:policy['supportDomains'].append(dict(id='all-classified-hanging-parts',sourceRegions=hanging,minimumRelativeArea=0.,orientation='same-bind-pose',bendingLengthMm=25.))
    body,supported=classify_with_policy(data['operations'],data['sourceRegion'],policy);p=c['position'];t=c['triangles'];records=[];incidence=np.bincount(t.ravel(),minlength=len(p));inferred_roots=[];anchors=set()
    explicit=np.isin(data['sourceRegion'],hanging)&((data['operations']&32)==0)
    labels,groups=components(p,t,explicit)
    for part in groups:
        mask=explicit&(labels==part['label']);vertices,counts=np.unique(t[mask],return_counts=True);roots=vertices[counts<incidence[vertices]]
        if len(roots)>=3:continue
        height=p[vertices,1];span=float(np.ptp(height));grounded=mask&((data['operations']&3)!=0);candidates=np.unique(t[grounded]);reason='upper source body-support footprint'
        if len(candidates):candidates=candidates[p[candidates,1]>=height.min()+.75*span]
        if len(candidates)<3:
            from reference_surface import boundary_edges
            edge=np.asarray(boundary_edges(t[mask]),int);candidates=np.unique(edge[:,:2]) if len(edge) else vertices;reason='upper boundary of classified hanging component'
        top=float(p[candidates,1].max());chosen=candidates[p[candidates,1]>=top-.05*max(span,1e-6)]
        if len(chosen)<3:chosen=candidates[np.argsort(p[candidates,1])[-3:]]
        chosen=np.union1d(roots,chosen)
        if len(chosen)<3:raise ValueError('Classified hanging component lacks a support footprint')
        anchors.update(map(int,chosen));inferred_roots.append(dict(component=part['label'],faces=part['faces'],reason=reason,vertices=chosen.tolist()))
    policy['supportAnchorVertices']=sorted(anchors)
    excluded={'armor-driven guard','plate-shaped part','body shell','limb shell','structured limb shell','compact applied detail','openwork or strap detail'}
    for region in sorted(set(map(int,data['sourceRegion']))-set(hanging)):
        role=roles.get(region,'unlabelled source region')
        if role in excluded:records.append(dict(region=region,role=role,decision='construction role follows body or carrier'));continue
        eligible=supported&(data['sourceRegion']==region);labels,groups=components(p,t,eligible);selected=[]
        for part in groups:
            mask=eligible&(labels==part['label']);vertices,counts=np.unique(t[mask],return_counts=True);roots=vertices[counts<incidence[vertices]];height=p[vertices,1];span=float(np.ptp(height));root_fraction=float((np.median(p[roots,1])-height.min())/span) if len(roots) and span>1e-6 else 0.
            # Actual top-supported extent distinguishes hanging cloth from a
            # supported patch enclosed by body-following cloth. No anatomical
            # halfspace, garment-name selector, panel-size cutoff or rear mask.
            hangs=len(roots)>=3 and span>1e-6 and root_fraction>=.65
            records.append(dict(region=region,role=role,component=part['label'],faces=part['faces'],rootVertices=len(roots),rootMedianHeightFraction=root_fraction,decision='hanging from supports' if hangs else 'no top-supported hanging evidence'))
            if hangs:selected.append(part['label'])
        if selected:policy['supportDomains'].append(dict(id='analyzed-hanging-region-'+str(region),sourceRegions=[region],componentLabels=selected,minimumRelativeArea=0.,orientation='same-bind-pose',bendingLengthMm=25.))
    # Selected regions can join into a larger component and consume an apparent
    # interface. Validate support on the final union, not each region in isolation.
    domain=np.zeros(len(t),bool)
    for item in policy['supportDomains']:
        chosen,_=select_domain(p,t,supported,data['sourceRegion'],item);domain|=chosen
    fixed=np.zeros(len(p),bool);fixed[np.unique(t[~domain])]=True;fixed[np.unique(t[body])]=True;fixed[list(anchors)]=True
    labels,groups=components(p,t,domain)
    for part in groups:
        mask=domain&(labels==part['label']);vertices=np.unique(t[mask]);roots=vertices[fixed[vertices]]
        if len(roots)>=3:continue
        height=p[vertices,1];span=float(np.ptp(height));candidates=np.unique(t[mask&((data['operations']&3)!=0)])
        if len(candidates):candidates=candidates[p[candidates,1]>=height.min()+.75*span]
        if len(candidates)<3:
            from reference_surface import boundary_edges
            edge=np.asarray(boundary_edges(t[mask]),int);candidates=np.unique(edge[:,:2]) if len(edge) else vertices
        top=float(p[candidates,1].max());chosen=candidates[p[candidates,1]>=top-.05*max(span,1e-6)]
        if len(chosen)<3:chosen=candidates[np.argsort(p[candidates,1])[-3:]]
        chosen=np.union1d(roots,chosen);anchors.update(map(int,chosen));inferred_roots.append(dict(component=part['label'],faces=part['faces'],reason='upper support footprint of combined hanging domain',vertices=chosen.tolist()))
    policy['supportAnchorVertices']=sorted(anchors)
    policy['analysisReport']=str(out/'classification-report.json');path=out/'policy.json';path.write_text(json.dumps(policy,indent=2)+'\n');np.savez_compressed(out/'source-analysis.npz',**data)
    report=dict(explicitHangingRegions=hanging,domains=len(policy['supportDomains']),inferredRootComponents=inferred_roots,componentDecisions=records,sourceReplay=replay,inputHashes={str(q):digest(q) for q in [source_path,control_path]+([spec['parts']] if spec.get('parts') and Path(spec['parts']).exists() else [])},scope='Every source region analyzed. Entire explicitly classified hanging parts override incidental interior body-proximity labels; real interfaces and skin anchors remain supports.')
    (out/'classification-report.json').write_text(json.dumps(report,indent=2)+'\n');return path,report
