"""Guarded clothing-layer clearance, retaining the preceding fit on regression."""
import numpy as np
from zone_shell_coherence import detect
from zone_skin_clearance import repair
from zone_native_shells import detect as detect_native,summary as native_summary
from zone_orientation import audit as orientation_audit

def apply(mesh,q,initial,binding,report,graph,cloth,assembly_frame,source_reference_normals=None,context=None,shell_evidence=None):
    p,t=mesh['position'],mesh['triangles']
    if shell_evidence is None:
        pairs,evidence=detect(mesh,graph['faceZone'],report,partial_zone_patches=True);native_shells=detect_native(mesh,report)
    else:pairs,evidence,native_shells=shell_evidence
    # A two-sided shell can bend: penalize differential motion, rather than
    # freezing an offset vector that belongs to the preceding surface frame.
    attempts=[];candidates=[]
    for strategy in ('source-finite','adaptive-support'):
        proposal,audit=repair(p,t,q,initial,binding,report,graph,mesh['sourceFace'],cloth,pairs,True,assembly_frame,native_shells,rigid_shells=False,source_native_positions=mesh.get('sourcePosition'),source_reference_normals=source_reference_normals,context=context,contact_strategy=strategy)
        audit=assess(q,proposal,t,audit,orientation_audit(mesh,q,proposal,binding,report,graph,source_reference_normals))
        last=audit['passes'][-1].get('solve',{}) if audit['passes'] else {}
        complete=bool(audit['adopted'] and audit['remainingClothingPairs']==0 and audit['remainingNovelSkinClothPairs']==0 and last.get('maximumDeficitMm',0.)<=1e-3)
        attempts.append(dict(discretization=strategy,complete=complete,adopted=audit['adopted'],remainingSkinPairs=audit['remainingNovelSkinClothPairs'],remainingClothingPairs=audit['remainingClothingPairs'],rejectionReasons=audit['rejectionReasons']))
        candidates.append((proposal,audit))
        if complete:break
    choice=next((i for i,v in enumerate(attempts) if v['complete']),min(range(len(attempts)),key=lambda i:(not attempts[i]['adopted'],attempts[i]['remainingSkinPairs']+attempts[i]['remainingClothingPairs'])))
    proposal,audit=candidates[choice];audit['contactDiscretizations']=attempts;audit['selectedContactDiscretization']=attempts[choice]['discretization']
    audit.update(sourceShellEvidence=evidence,elasticShells=True,physicsAttachmentsModified=False,sourceGeometryModified=False)
    if native_shells is not None:audit['nativeShellEvidence']=native_summary(native_shells)
    return proposal if audit['adopted'] else q.copy(),audit

def assess(q,proposal,t,audit,orientation_evidence=None):
    audit=dict(audit)
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    a,b=cross(q),cross(proposal);valid=np.linalg.norm(a,axis=1)>1e-10;flips=int((np.sum(a[valid]*b[valid],axis=1)<=0).sum())
    improved=audit['remainingClothingPairs']<audit['initialClothingPairs'] or audit['initialClothingPairs']==0
    reasons=[]
    if not np.isfinite(proposal).all():reasons.append('nonfinite-proposal')
    unresolved=orientation_evidence['unverifiedChanges'] if orientation_evidence is not None else flips
    if unresolved:reasons.append('face-orientation-regression')
    if audit['introducedIndependentNativeRegions']:reasons.append('new-independent-crossing-region')
    if audit['remainingNovelSkinClothPairs']>audit['initialNovelSkinClothPairs']:reasons.append('skin-clearance-regression')
    if audit.get('introducedSkinNativeRegions'):reasons.append('new-skin-crossing-region')
    if audit['skinMovementMm']>1e-6 or audit['uvMovementMm']>1e-6:reasons.append('exact-attachment-moved')
    if not improved:reasons.append('no-independent-contact-improvement')
    adopted=not reasons
    audit.update(adopted=adopted,rejectionReasons=reasons,orientationChanges=flips,retainedIndependentContacts=audit['remainingClothingPairs'] if adopted else audit['initialClothingPairs'])
    if orientation_evidence is not None:audit['orientationEvidence']=orientation_evidence
    return audit
