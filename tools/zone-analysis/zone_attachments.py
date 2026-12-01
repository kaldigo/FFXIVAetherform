"""Retained attachment features, distinct from solver instructions.

Exact boundary evidence and near-surface contact candidates are separate.
Contact candidates never become a fastening solely because they are close.
"""
import numpy as np
from scipy.spatial import cKDTree
from compare_af_bases import point_triangle


def detect_features(source,surface,labels):
    records=[];grouped={}
    for edge in surface['attachments']:
        zones=tuple(sorted(set(int(labels[f]) for f in edge['faces'])))
        grouped.setdefault((zones,edge['kind']),[]).append(edge)
    for (zones,kind),edges in sorted(grouped.items()):
        # Retain individual edge witnesses, so disconnected curves are not
        # misrepresented as one straight span.
        records.append(dict(id=len(records),kind='boundary-attachment-evidence',zones=list(zones),confidence=min(e['confidence'] for e in edges),provenNativeConnection=kind=='native-shared-boundary',sourceEdges=edges,lengthMm=float(sum(e['lengthMm'] for e in edges)),useAsHardAttachment=False))
    tri=source.position[source.triangles];centre=tri.mean(1);tree=cKDTree(centre);sheet=np.full(len(tri),-1,int)
    for i,faces in enumerate(surface['sheets']):sheet[faces]=i
    groups={};samples=0
    for si,faces in enumerate(surface['sheets']):
        if source.skin[faces].all():continue
        boundary=np.array([v for e in surface['free'] if sheet[e['face']]==si for v in e['vertices']],int)
        vertices=np.unique(boundary) if len(boundary) else np.unique(surface['triangles'][faces])
        if len(vertices)>160:vertices=vertices[np.linspace(0,len(vertices)-1,160).astype(int)]
        points=source.position[vertices];samples+=len(points)
        _,candidates=tree.query(points,k=min(64,len(tri)))
        if candidates.ndim==1:candidates=candidates[:,None]
        distance,bary=point_triangle(points[:,None],tri[candidates]);valid=(sheet[candidates]!=si)&surface['active'][candidates]&~source.skin[candidates]
        distance=np.where(valid,distance,np.inf);best=np.argmin(distance,axis=1);hit=candidates[np.arange(len(points)),best];gap=distance[np.arange(len(points)),best]
        for q in np.flatnonzero(gap<=2.):
            other=int(sheet[hit[q]]);key=tuple(sorted((si,other)))
            if other<0:continue
            host=np.einsum('i,ij->j',bary[q,best[q]],tri[hit[q]])
            agreement=float(1-.5*np.abs(source.weights[faces].mean(0)-source.weights[hit[q]]).sum())
            incident=faces[np.any(surface['triangles'][faces]==vertices[q],axis=1)]
            signed=float((points[q]-host)@surface['normal'][hit[q]])
            groups.setdefault(key,[]).append(dict(vertex=int(vertices[q]),sourceSheet=si,sourceZones=sorted(set(int(labels[f]) for f in incident)),hostFace=int(hit[q]),hostZone=int(labels[hit[q]]),point=points[q].tolist(),hostPoint=host.tolist(),gapMm=float(gap[q]),signedHostGapMm=signed,weightAgreement=agreement))
    for (a,b),witnesses in sorted(groups.items()):
        points=np.array([w['point'] for w in witnesses]);zones=sorted(set(int(labels[f]) for f in np.r_[surface['sheets'][a],surface['sheets'][b]]))
        agreement=float(np.mean([w['weightAgreement'] for w in witnesses]));confidence=min(.55,.15+.03*min(len(witnesses),8)+.12*agreement)
        records.append(dict(id=len(records),kind='surface-contact-candidate',sheets=[a,b],zones=zones,confidence=confidence,provenNativeConnection=False,useAsHardAttachment=False,
                            evidence=['near-surface boundary samples','source weight agreement measured','proximity does not prove fastening'],witnesses=witnesses,centroidMm=points.mean(0).tolist(),boundsMm=[points.min(0).tolist(),points.max(0).tolist()],weightAgreement=agreement))
    return records,dict(sampledBoundaryVertices=samples,candidateSearch='nearest 64 face centres with exact witness-to-triangle projection; candidate detection is not exhaustive',contactToleranceMm=2.,hardAttachmentsInferredFromProximity=0)


def carrier_hypotheses(source,zones,features):
    """Compact applied parts need more than contact to propose a carrier."""
    spans=[]
    for zone in zones:
        p=source.position[np.unique(source.triangles[zone['sourceFaces']])]
        spans.append(float(2*np.linalg.norm(p-p.mean(0),axis=1).max(initial=0)))
        zone['carrierHypotheses']=[]
    for feature in features:
        if feature['kind']!='surface-contact-candidate':continue
        pairs={}
        for witness in feature['witnesses']:
            for a in witness['sourceZones']:
                b=witness['hostZone']
                if a==b or min(a,b)<0:continue
                if zones[a]['areaMm2']>zones[b]['areaMm2']:a,b=b,a
                pairs.setdefault((a,b),[]).append(witness)
        for (child,parent),witnesses in pairs.items():
            if zones[child]['model']=='skin' or zones[parent]['model']=='skin':continue
            ratio=zones[child]['areaMm2']/max(zones[parent]['areaMm2'],1e-9)
            compact=spans[child]/max(spans[parent],1e-9)
            agreement=float(np.mean([w['weightAgreement'] for w in witnesses]))
            if ratio>.2 or compact>.5 or agreement<.8:continue
            confidence=min(.7,feature['confidence']+.15*(1-compact))
            zones[child]['carrierHypotheses'].append(dict(zone=parent,feature=feature['id'],confidence=confidence,areaRatio=ratio,spanRatio=compact,weightAgreement=agreement,evidence=['contact witnesses','compact relative to carrier','compatible source rig'],acceptedAsHardAttachment=False))
    for zone in zones:zone['carrierHypotheses'].sort(key=lambda x:(-x['confidence'],x['zone']))
    return dict(candidateRelationships=sum(len(z['carrierHypotheses']) for z in zones),cyclesPossible=False,reason='Every proposed carrier has strictly greater source area; candidates are not hard constraints')
