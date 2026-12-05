"""Distinguish newly reversed faces from source-verified restoration of old folds."""
import numpy as np
from zone_solve import polar,triangle_frames
from compare_af_bases import closest_surface

def audit(mesh,before,after,binding,report,graph,source_reference_normals=None):
    if callable(source_reference_normals):source_reference_normals=source_reference_normals(after)
    p,t=mesh['position'],mesh['triangles'];cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    source,old,new=cross(p),cross(before),cross(after);valid=np.linalg.norm(old,axis=1)>1e-10;changed=np.flatnonzero(valid&(np.sum(old*new,axis=1)<=0));records=[]
    for face in changed:
        zid=int(graph['faceZone'][face]);zone=report['zones'][zid];model=zone.get('effectiveModel',zone['model']);R=None;reference=None;trusted=False
        if source_reference_normals is not None:
            expected=source_reference_normals[face];length=np.linalg.norm(expected)
            cosine=float(new[face]@expected/max(np.linalg.norm(new[face])*length,1e-20));ratio=float(np.linalg.norm(new[face])/max(np.linalg.norm(source[face]),1e-20))
            verified=bool(length>1e-10 and cosine>1e-4 and ratio>1e-4)
            records.append(dict(face=int(face),reference='authoritative source support/body frame',afterCosine=cosine,afterAreaRatio=ratio,verifiedRestoration=False,verifiedSourceOrientation=verified));continue
        if zone['model']=='body-relative' or model=='skin':
            R=polar(binding['bodyRotation'][t[face]].mean(0));reference='body-derived source frame';trusted=True
        elif zone.get('carrier'):
            parent=int(zone['carrier']['zone']);parent_zone=report['zones'][parent];faces=np.flatnonzero(graph['faceZone']==parent)
            if len(faces) and parent_zone['model']=='body-relative':
                _,hit,_=closest_surface(p[t[[face]]].mean(1),p[t[faces]]);host=int(faces[hit[0]])
                if np.linalg.norm(old[host])>1e-10 and np.linalg.norm(source[host])>1e-10:
                    R=(triangle_frames(before[t[[host]]])@triangle_frames(p[t[[host]]]).transpose(0,2,1))[0]
                    expected=polar(binding['bodyRotation'][t[host]].mean(0))@source[host]
                    trusted=float(old[host]@expected/max(np.linalg.norm(old[host])*np.linalg.norm(expected),1e-20))>.5
                    reference=f'source carrier face {host}'
        if R is None:
            records.append(dict(face=int(face),verifiedRestoration=False,reason='No reliable original body/carrier frame'));continue
        expected=R@source[face];cos=lambda n:float(n@expected/max(np.linalg.norm(n)*np.linalg.norm(expected),1e-20));before_cos,after_cos=cos(old[face]),cos(new[face]);source_area=max(np.linalg.norm(source[face]),1e-20);old_ratio=float(np.linalg.norm(old[face])/source_area);new_ratio=float(np.linalg.norm(new[face])/source_area)
        restored=bool(trusted and before_cos<-.2 and after_cos>.5 and new_ratio>.1 and new_ratio>1.05*old_ratio)
        records.append(dict(face=int(face),reference=reference,trustedCarrier=trusted,beforeCosine=before_cos,afterCosine=after_cos,beforeAreaRatio=old_ratio,afterAreaRatio=new_ratio,verifiedRestoration=restored))
    return dict(changedFaces=int(len(changed)),verifiedRestorations=int(sum(v['verifiedRestoration'] for v in records)),unverifiedChanges=int(sum(not(v['verifiedRestoration'] or v.get('verifiedSourceOrientation',False)) for v in records)),faces=records)
