import numpy as np
from scipy.spatial import cKDTree
from compare_af_bases import closest_surface

def compile_layers(mesh,report,graph,body):
    p=mesh['nativeFlatPosition'];t=mesh['triangles'];fz=graph['faceZone'];zones=report['zones']
    independent=[z['id'] for z in zones if z.get('effectiveModel',z['model'])=='supported-sheet' and not z.get('carrier')]
    samples={};records=[];candidates=[]
    for zid in [z['id'] for z in zones if z.get('effectiveModel',z['model'])!='skin']:
        faces=np.flatnonzero(fz==zid);tri=p[t[faces]]
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)
        faces=faces[area>1e-8];cross=cross[area>1e-8];area=area[area>1e-8]
        if not len(faces):continue
        pick=np.linspace(0,len(faces)-1,min(256,len(faces)),dtype=int)
        native=np.unique(mesh['sourceFace'][faces]);original=mesh['sourcePosition'][native]
        scale=float(np.median(np.linalg.norm(np.roll(original,-1,axis=1)-original,axis=2).max(1)))
        roots=np.asarray(graph['roots'][zid],int)
        samples[zid]=dict(faces=faces,points=p[t[faces[pick]]].mean(1),normal=cross[pick]/area[pick,None],
            scale=scale,roots=roots,area=float(area.sum()/2))
    for ai,a in enumerate(independent):
        if a not in samples:continue
        for b in independent[ai+1:]:
            if b not in samples:continue
            aa,bb=samples[a],samples[b]
            if min(aa['area'],bb['area'])/max(aa['area'],bb['area'])<.25:continue
            # Broadly overlapping close sheets, rather than neighbours that
            # happen to meet at a seam. Scale follows original face dimensions.
            limit=.15*min(aa['scale'],bb['scale'])
            proofs=[]
            for child,host in [(a,b),(b,a)]:
                c,h=samples[child],samples[host]
                distance,face,bary=closest_surface(c['points'],p[t[h['faces']]])
                ht=p[t[h['faces'][face]]];hn=np.cross(ht[:,1]-ht[:,0],ht[:,2]-ht[:,0]);hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1e-20)
                parallel=np.abs(np.sum(c['normal']*hn,axis=1))>.8
                covered=(distance<=limit)&parallel
                proofs.append(dict(child=child,host=host,coverage=float(covered.mean()),
                    distance=distance,point=c['points'],projection=np.einsum('ni,nij->nj',bary,ht),covered=covered))
            if min(x['coverage'] for x in proofs)<.65:continue
            if not len(aa['roots']) or not len(bb['roots']):continue
            root_cover=[]
            for c,h in [(aa,bb),(bb,aa)]:
                distance,_=cKDTree(p[h['roots']]).query(p[c['roots']])
                root_cover.append(float(np.mean(distance<=limit)))
            record=dict(zones=[int(a),int(b)],gapLimitMm=limit,
                mutualCoverage=[x['coverage'] for x in proofs],supportCoverage=root_cover)
            records.append(record)
            # This is a common shape-transport relationship, not a new physical
            # attachment. Nested linings can have different support rims. Keep
            # that evidence and preserve their actual controls during transport.
            proof=proofs[0];use=proof['covered'];x=proof['point'][use];y=proof['projection'][use]
            middle=(x+y)/2;_,bf,bc=closest_surface(middle,body)
            anchor=np.einsum('ni,nij->nj',bc,body[bf]);outward=middle-anchor
            direction=np.sum((x-y)*outward,axis=1)/np.maximum(np.linalg.norm(outward,axis=1),1e-12)
            precision=max(1e-6,float(np.spacing(np.float32(np.abs(p).max()/1000)))*2000)
            valid=np.abs(direction)>precision
            positive=float(np.mean(direction[valid]>0)) if valid.any() else .5
            confidence=max(positive,1-positive)
            record.update(orderConfidence=confidence,medianRadialOffsetMm=float(np.median(direction)))
            if confidence<.75:
                record['accepted']=False;record['reason']='No consistent source inner/outer order';continue
            parent,child=(b,a) if positive>.5 else (a,b)
            record.update(accepted=True,parent=int(parent),child=int(child))
            candidates.append((float(np.median(proof['distance'][use])),child,parent))
    parent={};chosen=[]
    for distance,child,host in sorted(candidates):
        if child in parent:continue
        ancestor=host
        while ancestor in parent:ancestor=parent[ancestor]
        if ancestor==child:continue
        parent[child]=host;chosen.append(dict(child=int(child),parent=int(host),medianDistanceMm=distance))
    primary_stack_ids=set(parent)|set(parent.values())
    # Layer order and deformation-driver selection are different decisions.
    # Prefer a sheet with a real shared seam to the fitted body/bodice over
    # an independently supported lining whose roots are only estimated.
    primary_groups=[];remaining=set(primary_stack_ids)
    body_faces=np.array([zones[int(z)].get('effectiveModel',zones[int(z)]['model']) in ['body-relative','skin']
                         and not zones[int(z)].get('carrier') for z in fz])
    body_vertices=np.unique(t[body_faces])
    while remaining:
        group={remaining.pop()};changed=True
        while changed:
            changed=False
            for r in chosen:
                if r['child'] in group or r['parent'] in group:
                    before=len(group);group.update([r['child'],r['parent']]);changed|=len(group)>before
        remaining-=group;scores={}
        for zid in group:
            tri=t[fz==zid];edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
            edges=edges[np.isin(edges,body_vertices).all(1)]
            scores[zid]=float(np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1).sum())
        fallback=next(z for z in sorted(group) if z not in parent)
        driver=max(sorted(group),key=lambda z:scores[z]) if max(scores.values(),default=0)>1e-6 else fallback
        primary_groups.append(dict(zones=sorted(group),driver=int(driver),sharedBodySeamLengthMm=scores,
            driverPolicy='source topology support; physical inner/outer order retained separately'))
    # A coincident patch can use different triangles and therefore escape
    # native-face alias detection. It must still share the host's field.
    body_relative=[int(z['id']) for z in zones if z.get('effectiveModel',z['model'])=='body-relative' and not z.get('carrier')]
    precision=max(1e-6,float(np.spacing(np.float32(np.abs(p).max()/1000)))*2000)
    for child in body_relative:
        if child in parent or child not in samples:continue
        c=samples[child];choices=[]
        for host in body_relative:
            if host==child or host not in samples:continue
            h=samples[host]
            if c['area']>=.25*h['area']:continue
            distance,hit,_=closest_surface(c['points'],p[t[h['faces']]])
            ht=p[t[h['faces'][hit]]];hn=np.cross(ht[:,1]-ht[:,0],ht[:,2]-ht[:,0]);hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1e-20)
            if not np.all((distance<=precision)&(np.abs(np.sum(c['normal']*hn,axis=1))>.999)):continue
            vertices=np.unique(t[c['faces']]);vd,_,_=closest_surface(p[vertices],p[t[h['faces']]])
            if np.max(vd,initial=0)>precision:continue
            choices.append((float(h['area']),host,float(np.median(distance))))
        if choices:
            _,host,distance=min(choices);parent[child]=host
            chosen.append(dict(child=child,parent=host,medianDistanceMm=distance,kind='coincident-source-patch'))
            records.append(dict(child=child,parent=host,relationship='Coincident full source patch',allVerticesVerified=True))
    coupled=set(parent)|set(parent.values())
    for zid in graph['order']:
        z=zones[zid]
        carrier=z.get('carrier',{});child=int(z['id']);host=carrier.get('zone')
        if child in parent or host not in samples or child not in samples:continue
        if host not in coupled:continue
        if z.get('effectiveModel',z['model'])=='articulated-shell' or zones[host].get('effectiveModel',zones[host]['model'])=='articulated-shell':
            continue # Keep the existing corotating shell/frame transport.
        if carrier.get('kind')!='applied-carrier':continue
        c,h=samples[child],samples[host]
        distance,hit,_=closest_surface(c['points'],p[t[h['faces']]])
        ht=p[t[h['faces'][hit]]];hn=np.cross(ht[:,1]-ht[:,0],ht[:,2]-ht[:,0]);hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1e-20)
        close=(distance<=.15*h['scale'])&(np.abs(np.sum(c['normal']*hn,axis=1))>.8)
        coverage=float(close.mean())
        records.append(dict(child=child,parent=int(host),relationship='Existing analyzed carrier',wholeSurfaceCoverage=coverage))
        if coverage<.65 and carrier.get('kind')!='applied-carrier':continue
        parent[child]=int(host);chosen.append(dict(child=child,parent=int(host),medianDistanceMm=float(np.median(distance)),kind='source-applied-surface'))
        coupled.add(child)
    # A disconnected ornament can be split into several analysis zones on the
    # same source sheet. Carry that complete sheet from its measured support
    # footprint; proximity does not turn its interior into body-following cloth.
    details=[];stack_ids=set(parent)|set(parent.values());by_sheet={}
    for zid in independent:
        if zid not in primary_stack_ids:by_sheet.setdefault(zones[zid]['sheet'],[]).append(zid)
    for sheet,members in by_sheet.items():
        if any(zid not in samples for zid in members):continue
        area=sum(samples[zid]['area'] for zid in members)
        hosts=[host for host in stack_ids if host not in members and area<.25*samples[host]['area']]
        roots=np.unique(np.concatenate([samples[zid]['roots'] for zid in members]))
        if not len(roots) or not hosts:continue
        choices=[]
        for host in hosts:
            distance,_,_=closest_surface(p[roots],p[t[samples[host]['faces']]])
            # A suspended detail's support can sit beyond the tight layer gap.
            # Use the host's original cell span for its support footprint.
            limit=samples[host]['scale'];coverage=float(np.mean(distance<=limit))
            if coverage>=.65:choices.append((float(np.median(distance)),host,coverage))
        if not choices:continue
        distance,host,coverage=min(choices)
        details.append(dict(zones=list(map(int,members)),parent=int(host),roots=roots.tolist(),
            medianRootDistanceMm=distance,supportCoverage=coverage,sourceSheet=int(sheet),
            kind='source-supported-detail-sheet'))
    # Preserve existing carrier dependencies as well as the new stack edges.
    all_parent={int(z['id']):int(z['carrier']['zone']) for z in zones if z.get('carrier')}
    all_parent.update(parent)
    for detail in details:
        for zid in detail['zones']:all_parent[zid]=detail['parent']
    remaining=list(graph['order']);order=[]
    while remaining:
        ready=[z for z in remaining if z not in all_parent or all_parent[z] in order]
        if not ready:raise ValueError('Layer transport graph contains a cycle')
        for z in ready:remaining.remove(z);order.append(z)
    return dict(relationships=chosen,details=details,order=order,decisions=records,driverFamilies=primary_groups,
        garmentSelectors=False,wholeSurfaceAddresses=True)
