"""Final geometry gates with explicit source frames and finite contact evidence.

Raw initial-field warnings and two-sided/boundary contacts remain diagnostic.
They must not substitute for the final surface's geometric checks.
"""
import numpy as np
from zone_solve import polar,triangle_frames
from compare_af_bases import closest_surface
from mesh_crossings import crossing_pairs
from zone_contact_geometry import proper_mask
from zone_layers import layer_rows

def source_orientation(mesh,q,binding,report,graph,assembly,solve_records=(),return_reference=False):
    p,t=mesh['position'],mesh['triangles'];fz=graph['faceZone'];cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    source,current=cross(p),cross(q);reference=np.zeros_like(source);methods=[]
    support_frames={int(v['zone']):np.asarray(v['sourceFrame']) for v in solve_records if 'sourceFrame' in v}
    for zone in report['zones']:
        ids=np.flatnonzero(fz==zone['id']);model=zone.get('effectiveModel',zone['model'])
        if not len(ids):continue
        if zone.get('carrier'):
            parents=np.flatnonzero(fz==zone['carrier']['zone']);_,hit,_=closest_surface(p[t[ids]].mean(1),p[t[parents]]);host=parents[hit];R=triangle_frames(q[t[host]])@triangle_frames(p[t[host]]).transpose(0,2,1);method='source-addressed local carrier frame'
        elif zone['id'] in support_frames:
            frame=support_frames[zone['id']]
            if not np.allclose(frame.T@frame,np.eye(3),atol=1e-6) or abs(np.linalg.det(frame)-1)>1e-6:raise ValueError('Invalid source support frame')
            R=np.broadcast_to(frame,(len(ids),3,3));method='recorded source support-solve frame'
        elif model=='supported-sheet':R=np.broadcast_to(assembly,(len(ids),3,3));method='proper assembly support frame'
        else:R=polar(binding['bodyRotation'][t[ids]].mean(1));method='transported source body frame'
        reference[ids]=np.einsum('nij,nj->ni',R,source[ids]);methods.append(dict(zone=int(zone['id']),method=method))
    valid=np.linalg.norm(source,axis=1)>1e-9;cosine=np.sum(reference*current,axis=1)/np.maximum(np.linalg.norm(reference,axis=1)*np.linalg.norm(current,axis=1),1e-20);bad=np.flatnonzero(valid&(cosine<=0));ratio=np.linalg.norm(current,axis=1)/np.maximum(np.linalg.norm(source,axis=1),1e-20)
    collapsed=np.flatnonzero(valid&((np.linalg.norm(current,axis=1)<1e-9)|(ratio<1e-4)))
    audit=dict(opposedFaces=bad.tolist(),collapsedFaces=collapsed.tolist(),faceEvidence=[dict(face=int(f),nativeFace=int(mesh['sourceFace'][f]),zone=int(fz[f]),cosine=float(cosine[f]),areaRatio=float(ratio[f])) for f in bad],referenceMethods=methods,minimumAreaRatio=float(ratio[valid].min(initial=1.)))
    return (audit,reference) if return_reference else audit

def finite_clearance(mesh,q,initial,binding,report,graph,cloth,deferred_regions=(),context=None):
    p,t=mesh['position'],mesh['triangles'];skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']]);data=layer_rows(p,t,q,graph['faceZone'],report,skin,cloth=cloth,finite_hosts=True,include_addresses=True,context=context)
    if data is None:return dict(unsatisfiedRows=0,maximumDeficitMm=0.,negativeOrderRows=0,violations=[])
    C,bound,kinds,addresses=data;current=C@q.ravel();raw_gap=C@initial.ravel();cap=raw_gap>1e-4;bound=np.where(cap,np.minimum(bound,raw_gap),bound)
    exact=binding['uvBackedVertex'].copy();exact[np.unique(t[skin])]=True
    authority=np.asarray(abs(C)@np.repeat(~exact,3).astype(float)).ravel();compatible=(authority<1e-10)&(current>1e-3)&(current<bound);bound[compatible]=current[compatible]
    deficit=bound-current;raw_bad=np.flatnonzero(deficit>1e-3);deferred={tuple(sorted(map(int,v))) for v in deferred_regions};key=lambda row:tuple(sorted(map(int,mesh['sourceFace'][addresses[row]]))) if (addresses[row]>=0).all() else ()
    allowed=np.array([key(row) in deferred for row in raw_bad],bool);bad=raw_bad[~allowed]
    return dict(unsatisfiedRows=int(len(bad)),maximumDeficitMm=float(np.maximum(deficit[bad],0).max(initial=0)),negativeOrderRows=int((current[bad]<-1e-3).sum()),deferredRows=raw_bad[allowed].tolist(),compatiblePositiveHardJoins=int(compatible.sum()),violations=[dict(row=int(row),kind=kinds[row],nativeRegion=list(key(row)),deficitMm=float(deficit[row]),signedGapMm=float(current[row]),vertices=np.unique(C[row].indices//3).tolist()) for row in bad])

def contacts(mesh,q,shell_contact,deferred_regions=()):
    p,t,native=mesh['position'],mesh['triangles'],mesh['sourceFace'];original=crossing_pairs(p[t],p[t],self_faces=t);current=crossing_pairs(q[t],q[t],self_faces=t)
    keys=lambda pairs:{tuple(sorted(map(int,row))) for row in native[pairs] if row[0]!=row[1]};baseline=keys(original);novel=np.array([pair for pair in current if native[pair[0]]!=native[pair[1]] and tuple(sorted(map(int,native[pair]))) not in baseline],int).reshape(-1,2)
    paired=np.array([shell_contact(int(a),int(b)) for a,b in novel],bool);proper=proper_mask(q,t,novel);penetrations=novel[proper&~paired];deferred={tuple(sorted(map(int,v))) for v in deferred_regions};allowed=np.array([tuple(sorted(map(int,native[v]))) in deferred for v in penetrations],bool);blocking=penetrations[~allowed]
    return dict(sourceCrossingPairs=int(len(original)),targetCrossingPairs=int(len(current)),novelNativeCrossingPairs=[list(v) for v in sorted(keys(novel))],novelNativeCrossingPairCount=len(keys(novel)),rawNovelDensePairs=novel.tolist(),provenShellCounterpartContacts=int(paired.sum()),boundaryOnlyIndependentContacts=int((~proper&~paired).sum()),independentPenetrations=blocking.tolist(),independentPenetrationRegions=[list(v) for v in sorted(keys(blocking))],deferredPenetrations=penetrations[allowed].tolist(),completeAabbSearch=True,rawContactsRetained=True)

def analysis_readiness(report,graph,solve):
    failures=[];resolved=[];assembly=np.asarray(solve['assemblyFrame']);proper=bool(np.allclose(assembly.T@assembly,np.eye(3),atol=1e-6) and abs(np.linalg.det(assembly)-1)<1e-6)
    for zone in report['zones']:
        model=zone.get('effectiveModel',zone['model']);roots=graph['roots'].get(zone['id'],[])
        if model=='supported-sheet' and not zone.get('carrier'):
            if not len(roots):failures.append(dict(zone=zone['id'],reason='missing-support-roots'))
            elif not proper:failures.append(dict(zone=zone['id'],reason='missing-proper-support-frame'))
            elif zone.get('models',{}).get('supportOrientationUnderdetermined'):resolved.append(dict(zone=zone['id'],roots=len(roots),orientationPrior='proper assembly/body frame; root positions remain exact in the support solve'))
    if not solve.get('allCellsSolved'):failures.append(dict(reason='unsolved-cells'))
    return dict(ready=not failures,failures=failures,regularizedSupports=resolved,modelPreferenceUncertaintyRetained=True,confidencePolicy='Source model scores are uncalibrated preferences. They remain diagnostics; actual support solvability, final orientation, finite clearance and independent penetration checks determine static fit acceptance.')
