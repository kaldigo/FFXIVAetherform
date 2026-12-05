"""Solve internal cloth continuations jointly from independently grounded roots."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
_active=None


def components(report):
    zones=report['zones'];eligible={z['id'] for z in zones if z.get('effectiveModel',z['model'])=='supported-sheet' and not z.get('carrier') and z['models']['evidence'].get('clothArticulationMass',0)>.5 and not z['models'].get('formedSupportedPanel',False)}
    edges=[(z,n) for z in eligible if zones[z]['support']['kind']=='zone-continuation' for n in zones[z]['support'].get('neighbourZones',[]) if n in eligible]
    result=[];covered=set()
    if edges:
        a,b=np.array(edges,int).T;G=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(zones),len(zones))).tocsr();_,labels=connected_components(G,directed=True,connection='strong')
        for label in np.unique(labels[list(eligible)]):
            members=set(map(int,np.flatnonzero(labels==label)))&eligible
            if len(members)<2:continue
            if any(set(zones[z]['support'].get('neighbourZones',[]))-members for z in members):continue
            result.append(sorted(members));covered|=members
    for zid in sorted(eligible-covered):
        z=zones[zid]
        if z['support']['kind']=='open-boundary-support-candidate' and z['models']['evidence'].get('bodyContactAreaFraction',1.)==0 and not z['models'].get('structuralShape',{}).get('encirclingWrap',False):result.append([zid])
    return result


def install(prepared,body_reference,output):
    global _active
    from garment_zones import read_body_map
    from compare_af_bases import closest_surface
    from native_alias_contact import native_positions
    prepared=Path(prepared);mesh=dict(np.load(prepared/'source.npz'));report=json.loads((prepared/'zones.json').read_text());fz=np.load(prepared/'constraint-graph.npz')['faceZone'];members=components(report);dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
    raw,valid=native_positions(mesh);body=read_body_map(body_reference);data=[];ownership={}
    for ids in members:
        faces=np.flatnonzero(np.isin(fz,ids));vertices=np.unique(mesh['triangles'][faces]);distance=closest_surface(raw[vertices],body)[0]
        # This is the analyzer's existing measured contact band (model_scores),
        # evaluated at the exact native material samples rather than an internal seam.
        local_edges=np.sort(mesh['triangles'][faces][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        unique,counts=np.unique(local_edges,axis=0,return_counts=True);boundary=unique[counts==1]
        outside=np.flatnonzero(~np.isin(fz,ids));external=np.sort(mesh['triangles'][outside][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        base=len(mesh['position']);keys=external[:,0].astype(np.int64)*base+external[:,1]
        interface=boundary[np.isin(boundary[:,0].astype(np.int64)*base+boundary[:,1],keys)]
        rim=interface if len(interface) else boundary
        if len(rim):
            height=raw[vertices,1];span=max(float(np.ptp(height)),1e-6);mid=raw[rim,1].mean(1)
            rim=rim[mid>=mid.max()-.12*span]
        roots=np.unique(rim) if len(rim) else np.empty(0,int)
        contact=vertices[(distance<12.)&valid[vertices]&np.isin(vertices,roots)]
        index=len(data);data.append(dict(zones=ids,faces=faces,vertices=vertices,contact=contact));ownership.update({z:index for z in ids})
    _active=dict(triangles=mesh['triangles'],faceZone=fz,assemblies=data,ownership=ownership,destination=dest,events=[])
    (dest/'assemblies.json').write_text(json.dumps(dict(assemblies=[dict(zones=r['zones'],sourceQualifiedContactSamples=len(r['contact']),vertices=len(r['vertices']),internalContinuationSeamsAreBodyPins=False) for r in data],bodyContactBandMm=12.,contactBandSource='Existing garment_zones.model_scores body-contact test',garmentSelectors=False),indent=2))


def solve_group(zid,p,t,initial,rotation,fixed,report,graph,q,done,records,assembly,translation):
    from zone_solve import guided_patch
    active=_active
    if active is None or zid not in active['ownership']:return False
    if not np.array_equal(t,active['triangles']) or not np.array_equal(graph['faceZone'],active['faceZone']):raise ValueError('Joint support assembly belongs to another source')
    group=active['assemblies'][active['ownership'][zid]];faces=group['faces']
    if done[faces].all():return True
    vertices=group['vertices'];lookup=np.full(len(p),-1,int);lookup[vertices]=np.arange(len(vertices));local_t=lookup[t[faces]];seed=q[vertices].copy();protected=fixed[vertices].copy()
    # Exact skin/body-driven interfaces and already solved external cloth retain
    # their actual driver. Internal continuation roots are not new body pins.
    driven={z['id'] for z in report['zones'] if z.get('effectiveModel',z['model']) in ('skin','body-relative','articulated-shell') and not z.get('carrier')}
    driven_vertices=np.unique(t[np.isin(graph['faceZone'],list(driven))]);actual=np.intersect1d(vertices,driven_vertices)
    shared=np.intersect1d(vertices,np.unique(t[done]));protected[lookup[shared]]=True;protected[lookup[actual]]=True;seed[lookup[actual]]=initial[actual]
    contact=group['contact'];protected[lookup[contact]]=True;seed[lookup[contact]]=initial[contact]
    widths=[v['widthMm'] for v in report.get('transitions',[]) if any(z in v['zones'] for z in group['zones'])];length=float(np.median(widths)) if widths else 25.
    if protected.any():
        centre=p[vertices[protected]].mean(0);frame=(assembly,assembly@centre+translation)
        candidate,R=guided_patch(p[vertices],local_t,seed,protected,np.broadcast_to(assembly,(len(vertices),3,3)),length,frame,return_frame=True)
    else:candidate=p[vertices]@assembly.T+translation;R=assembly
    q[vertices]=candidate;q[fixed]=initial[fixed];done[faces]=True
    error=float(np.linalg.norm(candidate[protected]-seed[protected],axis=1).max(initial=0))
    event=dict(zones=group['zones'],qualifiedContactSamples=len(contact),exactOrSolvedExternalControls=int(protected.sum()),maximumRootErrorMm=error,driver='joint continuation from measured body/interface roots' if protected.any() else 'source cloth rig assembly; no measured external body attachment')
    active['events'].append(event);(active['destination']/'solve-events.json').write_text(json.dumps(active['events'],indent=2))
    for z in group['zones']:records.append(dict(zone=z,method='joint-source-support-assembly',maximumRootErrorMm=error,roots=int(protected.sum()),sourceFrame=R.tolist(),internalSeamsPinnedToBody=False))
    return True


def overlay(output):
    file=Path(output)/'zone_solve.py';code=file.read_text();marker="        zone=zones[zid];faces=np.flatnonzero(face_zone==zid)";assert code.count(marker)==1
    code=code.replace(marker,"        from joint_support_rims import solve_group as solve_joint_support_group\n        if solve_joint_support_group(zid,p,t,initial,rotation,fixed,report,graph,q,done,records,assembly,translation):continue\n"+marker)
    file.write_text(code)
