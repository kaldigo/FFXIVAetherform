"""Final geometry gates with explicit source frames and finite contact evidence.

Raw initial-field warnings and two-sided/boundary contacts remain diagnostic.
They must not substitute for the final surface's geometric checks.
"""
import numpy as np
from zone_solve import polar,triangle_frames
from compare_af_bases import closest_surface
from mesh_crossings import crossing_pairs
from zone_contact_geometry import proper_mask,native_join_mask
from zone_layers import layer_rows


def carrier_reference_field(mesh,report,graph,reference,solve_records=()):
    """Track moving host frames without repeating source correspondence queries."""
    p,t=mesh['position'],mesh['triangles'];fz=graph['faceZone'];rows=[]
    supported={int(v['zone']) for v in solve_records if 'sourceFrame' in v}
    source=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    for zone in report['zones']:
        carrier=zone.get('carrier')
        if not carrier or carrier['kind']=='articulated-continuation' or zone['id'] in supported:continue
        ids=np.flatnonzero(fz==zone['id']);parents=np.flatnonzero(fz==carrier['zone'])
        if not len(ids):continue
        _,hit,_=closest_surface(p[t[ids]].mean(1),p[t[parents]]);host=parents[hit]
        rows.append((ids,host,triangle_frames(p[t[host]]).transpose(0,2,1)))
    if not rows:return reference
    return CarrierReferenceField(t,source,reference,rows)


class CarrierReferenceField:
    """Per-stage arrays have ordinary ownership, with no callback cycles."""
    def __init__(self,t,source,reference,rows):
        self.triangles=t;self.source=source;self.reference=reference
        self.hosts=np.unique(np.concatenate([row[1] for row in rows]))
        self.indexed=[(ids,np.searchsorted(self.hosts,host),frame) for ids,host,frame in rows]
        self.face_host=np.full(len(t),-1,int);self.coordinates=np.zeros_like(source)
        for ids,host,frame in rows:self.face_host[ids]=host;self.coordinates[ids]=np.einsum('nij,nj->ni',frame,source[ids])

    def __call__(self,q):
        result=self.reference.copy();frames=triangle_frames(q[self.triangles[self.hosts]])
        for ids,hit,frame in self.indexed:result[ids]=np.einsum('nij,nj->ni',frames[hit]@frame,self.source[ids])
        return result

    def gradient(self,q,faces):
        t=self.triangles;child=t[faces];normal=self(q)[faces];a=q[child[:,1]]-q[child[:,0]];b=q[child[:,2]]-q[child[:,0]]
        g1=np.cross(b,normal);g2=np.cross(normal,a)
        vertices=np.c_[child,child];values=np.zeros((len(faces),6,3));values[:,:3]=np.stack((-g1-g2,g1,g2),axis=1)
        dynamic=self.face_host[faces]>=0;ids=faces[dynamic];host=t[self.face_host[ids]]
        if len(ids):
            e1=q[host[:,1]]-q[host[:,0]];e2=q[host[:,2]]-q[host[:,0]];length=np.linalg.norm(e1,axis=1);x=e1/length[:,None]
            cross=np.cross(e1,e2);size=np.linalg.norm(cross,axis=1);z=cross/size[:,None];N=np.cross(a[dynamic],b[dynamic]);k=self.coordinates[ids]
            gx=k[:,0,None]*N+k[:,1,None]*np.cross(N,z);gz=k[:,1,None]*np.cross(x,N)+k[:,2,None]*N
            gc=(gz-z*np.sum(z*gz,axis=1)[:,None])/size[:,None]
            h1=(gx-x*np.sum(x*gx,axis=1)[:,None])/length[:,None]+np.cross(e2,gc);h2=np.cross(gc,e1)
            vertices[dynamic,3:]=host;values[dynamic,3:]=np.stack((-h1-h2,h1,h2),axis=1)
        return vertices,values

    def affected_faces(self,vertices):
        ids=np.flatnonzero(self.face_host>=0)
        return ids[np.isin(self.triangles[self.face_host[ids]],vertices).any(1)]


def source_orientation(mesh,q,binding,report,graph,assembly,solve_records=(),return_reference=False):
    p,t=mesh['position'],mesh['triangles'];fz=graph['faceZone'];cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    source,current=cross(p),cross(q);reference=np.zeros_like(source);methods=[]
    support_frames={int(v['zone']):np.asarray(v['sourceFrame']) for v in solve_records if 'sourceFrame' in v}
    for zone in report['zones']:
        ids=np.flatnonzero(fz==zone['id']);model=zone.get('effectiveModel',zone['model'])
        if not len(ids):continue
        if zone['id'] in support_frames:
            frame=support_frames[zone['id']]
            if not np.allclose(frame.T@frame,np.eye(3),atol=1e-6) or abs(np.linalg.det(frame)-1)>1e-6:raise ValueError('Invalid source support frame')
            R=np.broadcast_to(frame,(len(ids),3,3));method='recorded source support-solve frame'
        elif zone.get('carrier',{}).get('kind')=='articulated-continuation':
            R=polar(binding['bodyRotation'][t[ids]].mean(1));method='transported source body field with carrier rim'
        elif zone.get('carrier'):
            parents=np.flatnonzero(fz==zone['carrier']['zone']);_,hit,_=closest_surface(p[t[ids]].mean(1),p[t[parents]]);host=parents[hit];R=triangle_frames(q[t[host]])@triangle_frames(p[t[host]]).transpose(0,2,1);method='source-addressed local carrier frame'
        elif model=='supported-sheet':R=np.broadcast_to(assembly,(len(ids),3,3));method='proper assembly support frame'
        else:R=polar(binding['bodyRotation'][t[ids]].mean(1));method='transported source body frame'
        reference[ids]=np.einsum('nij,nj->ni',R,source[ids]);methods.append(dict(zone=int(zone['id']),method=method))
        if model=='skin' and 'targetBodyNormal' in binding and 'sourceNormal' in mesh:
            # A non-rigid surface correspondence changes slopes as well as
            # rotations. A skinny triangle can rotate by more than 90 degrees
            # relative to the rigid frame while remaining outward on AF.
            # Use independent atlas normals for fully UV-addressed skin; these
            # do not depend on q and still reject actual inward-facing faces.
            trusted=binding.get('mappedUvBackedCorner',binding['sourceUvBackedCorner'])[ids].all(1)&binding['uvBackedVertex'][t[ids]].all(1)
            if 'nativeSkinFace' in binding:trusted&=~binding['nativeSkinFace'][ids]
            outward=binding['targetBodyNormal'][t[ids]].mean(1)
            native_normal=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'][ids],mesh['sourceNormal'][mesh['sourceFace'][ids]]).mean(1)
            winding=np.sum(source[ids]*native_normal,axis=1)
            if 'sourcePosition' in mesh:
                # Winding belongs to the original native triangle. A curved
                # reconstruction can change its local slope relative to the
                # authored normal; that must not reverse the meaning of
                # outward on the independently mapped target body.
                native=mesh['sourcePosition'][mesh['sourceFace'][ids]]
                native_cross=np.cross(native[:,1]-native[:,0],native[:,2]-native[:,0])
                winding=np.sum(native_cross*mesh['sourceNormal'][mesh['sourceFace'][ids]].mean(1),axis=1)
            fraction=float(binding.get('bodyMorphFraction',1.))
            if fraction<1.:
                # Intermediate references begin at the immutable reconstructed
                # geometry. Authored shading normals can oppose a valid curved
                # source cell, so they are not an orientation authority at zero.
                start=source[ids]*np.sign(winding)[:,None]
                start/=np.maximum(np.linalg.norm(start,axis=1)[:,None],1e-20)
                end=outward/np.maximum(np.linalg.norm(outward,axis=1)[:,None],1e-20)
                outward=(1-fraction)*start+fraction*end
            trusted&=(abs(winding)>1e-10)&(np.linalg.norm(outward,axis=1)>1e-8)
            reference[ids[trusted]]=outward[trusted]*np.sign(winding[trusted])[:,None]
            if trusted.any():methods[-1].update(uvSkinReference='Independent body surface normal with source winding',uvSkinFaces=int(trusted.sum()),bodyMorphFraction=fraction)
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

def contacts(mesh,q,shell_contact,deferred_regions=(),context=None):
    p,t,native=mesh['position'],mesh['triangles'],mesh['sourceFace'];original=context['sourceCrossingPairs'] if context is not None and 'sourceCrossingPairs' in context else crossing_pairs(p[t],p[t],self_faces=t);current=crossing_pairs(q[t],q[t],self_faces=t)
    keys=lambda pairs:{tuple(sorted(map(int,row))) for row in native[pairs] if row[0]!=row[1]};baseline=keys(original);novel=np.array([pair for pair in current if native[pair[0]]!=native[pair[1]] and tuple(sorted(map(int,native[pair]))) not in baseline],int).reshape(-1,2)
    paired=np.array([shell_contact(int(a),int(b)) for a,b in novel],bool);raw_proper=proper_mask(q,t,novel);proper=native_join_mask(p,q,t,novel,raw_proper);penetrations=novel[proper&~paired];deferred={tuple(sorted(map(int,v))) for v in deferred_regions};allowed=np.array([tuple(sorted(map(int,native[v]))) in deferred for v in penetrations],bool);blocking=penetrations[~allowed]
    return dict(sourceCrossingPairs=int(len(original)),targetCrossingPairs=int(len(current)),novelNativeCrossingPairs=[list(v) for v in sorted(keys(novel))],novelNativeCrossingPairCount=len(keys(novel)),rawNovelDensePairs=novel.tolist(),provenShellCounterpartContacts=int(paired.sum()),boundaryOnlyIndependentContacts=int((~proper&~paired).sum()),nativePrecisionJoinContacts=novel[raw_proper&~proper].tolist(),independentPenetrations=blocking.tolist(),independentPenetrationRegions=[list(v) for v in sorted(keys(blocking))],deferredPenetrations=penetrations[allowed].tolist(),completeAabbSearch=True,rawContactsRetained=True)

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
