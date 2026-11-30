"""Inspect the failed contour transition from its captured pre-transition mesh."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from diagnose_adaptive_constraints import contour_trace
from garment_contact_contours import conform
from garment_analysis import incidence
from mesh_crossings import crossing_pairs


def run(capture,output):
    capture=Path(capture);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    report=json.loads((capture/'capture-report.json').read_text());case=Path(report['case']);g=case/'geometry'
    source=dict(np.load(g/'reconstruction/normal-map-reference.npz'));inp=np.load(capture/'contour-input.npz')
    policy=json.loads((capture/'contour-policy.json').read_text());events=[]
    error=None
    old=sys.gettrace();sys.settrace(contour_trace(source,events,out))
    try:conform(source,inp['position'],inp['rotation'],policy)
    except ValueError as e:error=str(e)
    finally:sys.settrace(old)
    before=inp['position'];t=source['triangles'];inc=incidence(t);analysis=json.loads((g/'analysis.json').read_text());skin=set(analysis['skinFace']);records=[]
    def fn(p):
        q=p[t];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-300)
    original=fn(before)
    def hits(p,faces):
        q=p[t];q=q.mean(1)[:,None]+.99999*(q-q.mean(1)[:,None]);pairs=crossing_pairs(q[faces],q)
        return sorted(set((int(faces[i]),int(j)) for i,j in pairs if int(faces[i])!=int(j)))
    for event in events:
        width=event['widthMm'];d=np.load(out/('width-'+str(width)+'.npz'));p=d['position'];n=fn(p);ids=d['badFaces'];faces=[]
        for f in ids:
            neighbors=set()
            for e in [t[f][[0,1]],t[f][[1,2]],t[f][[2,0]]]:neighbors.update(inc[tuple(sorted(e))])
            neighbors.discard(int(f));adj=sorted(neighbors)
            faces.append(dict(face=int(f),nativeFace=int(source['sourceFace'][f]),skinFace=bool(int(f) in skin),neighbors=adj,
                neighborNormalAnglesBeforeDegrees=np.degrees(np.arccos(np.clip(original[adj]@original[f],-1,1))).tolist(),
                neighborNormalAnglesAfterDegrees=np.degrees(np.arccos(np.clip(n[adj]@n[f],-1,1))).tolist()))
        a=hits(before,ids);b=hits(p,ids)
        records.append(dict(widthMm=width,faces=faces,interiorCrossingsBefore=a,interiorCrossingsAfter=b,
                            newInteriorCrossings=[list(x) for x in set(b)-set(a)]))
    result=dict(case=report['case'],originalError=report['originalFailure'],replayedError=error,attempts=records,
        scope='Static pre/post contour analysis only. Triangle-normal reversal alone is not a proof of inverted topology; nearby dihedrals and shrunken-triangle interior intersections are recorded separately.')
    (out/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.capture,a.output)
