"""Read-only corner-level evidence for source UV attachment disagreements."""
import sys,json,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_binding import bind
from garment_analysis import digest
BASE=ROOT.parent/'Aetherform Refit Tool/outputs'

def inspect(case,out):
    prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';mesh=dict(np.load(prep/'source.npz'));report=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);captured={}
    def trace(frame,event,arg):
        frame.f_trace_lines=False
        if frame.f_code is bind.__code__ and event=='return':
            for k in ['corner_vertex','known','sa','ta','query','corner_sf','corner_bf','conflicts','native_uv','skinfaces']:captured[k]=frame.f_locals[k]
        return trace
    sys.settrace(trace)
    try:_,meta=bind(mesh,dict(skinFace=np.flatnonzero(skin).tolist(),inputHashes={str(prep/'source.npz'):digest(prep/'source.npz')}),np.load(BASE/'runtime-body-medium-v1/atlas.npz'),'ffxiv-mirrored-skin')
    finally:sys.settrace(None)
    records=[]
    for v in captured['conflicts']:
        ids=np.flatnonzero((captured['corner_vertex']==v)&captured['known']);sf=captured['skinfaces'][ids//3];uv=captured['query'][ids];sa=captured['sa'][ids];ta=captured['ta'][ids]
        atlas=np.load(BASE/'runtime-body-medium-v1/atlas.npz');bf=captured['corner_bf'][ids]
        records.append(dict(vertex=int(v),position=mesh['position'][v].tolist(),denseFaces=sf.tolist(),nativeFaces=mesh['sourceFace'][sf].tolist(),query=uv.tolist(),sourceAnchors=sa.tolist(),targetAnchors=ta.tolist(),sourceTriangles=atlas['sourceTriangles'][captured['corner_sf'][ids]].tolist(),bodyFaces=bf.tolist(),bodyTriangles=atlas['bodyTriangles'][bf].tolist(),bodyMappedPosition=atlas['mappedPosition'][atlas['bodyTriangles'][bf]].tolist(),sourceSpreadMm=float(np.linalg.norm(sa-sa[0],axis=1).max()),targetSpreadMm=float(np.linalg.norm(ta-ta[0],axis=1).max())))
    out.mkdir(parents=True,exist_ok=True);(out/(case+'.json')).write_text(json.dumps(dict(case=case,metadata=meta,conflicts=records),indent=2));print(case,[(v['vertex'],round(v['sourceSpreadMm'],4),round(v['targetSpreadMm'],4)) for v in records],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cases',nargs='+',required=True);a.add_argument('--output',required=True);v=a.parse_args()
    for c in v.cases:inspect(c,Path(v.output))
