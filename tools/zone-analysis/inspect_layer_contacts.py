"""Localize remaining independent clothing contacts on the latest saved trials."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from mesh_crossings import crossing_pairs,paired_intersections

BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
def strict(a,b,tolerance=1e-5):
    def span(x,y):
        n=np.cross(y[:,1]-y[:,0],y[:,2]-y[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
        s=np.einsum('fij,fj->fi',x-y[:,:1],n)
        return np.minimum(s.max(1),-s.min(1))
    depth=np.minimum(span(a,b),span(b,a))
    return depth>tolerance,depth

def inspect(case,out):
    prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';old=BASE/'zone-drape-layer-review-v2'/case/'medium';new=BASE/'zone-skin-clearance-v3'/case/'zone-candidate/mesh.npz'
    if not new.exists():new=old/'zone-candidate/mesh.npz'
    source=np.load(prep/'source.npz');p,t,native=source['position'],source['triangles'],source['sourceFace'];q=np.load(new)['position'];zones=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in fz]);cf=np.flatnonzero(~skin)
    before=cf[crossing_pairs(p[t[cf]],p[t[cf]],self_faces=t[cf])];inherited={tuple(sorted(map(int,v))) for v in native[before]}
    pairs=cf[crossing_pairs(q[t[cf]],q[t[cf]],self_faces=t[cf])]
    pairs=np.array([v for v in pairs if native[v[0]]!=native[v[1]] and tuple(sorted(map(int,native[v]))) not in inherited],int).reshape(-1,2)
    hit,depth=strict(q[t[pairs[:,0]]],q[t[pairs[:,1]]]);source_touch=paired_intersections(p[t[pairs[:,0]]],p[t[pairs[:,1]]])
    r=dict(case=case,input=str(new),densePairs=pairs.tolist(),strictPairs=pairs[hit].tolist(),planeStraddleMm=depth.tolist(),sourcePairTouches=source_touch.tolist(),faceZones=fz[pairs].tolist(),centres=q[t[pairs]].mean((1,2)).tolist())
    (out/f'{case}.json').write_text(json.dumps(r,indent=2));print(case,'contacts',len(pairs),'strict',int(hit.sum()),'max straddle',round(float(depth.max(initial=0)),5),'source exact contacts',int(source_touch.sum()),flush=True)

if __name__=='__main__':
    out=BASE/'zone-clothing-clearance-v1';out.mkdir(exist_ok=True)
    for case in ['credendum','mistwake','ruffled-dress','ao-dai','etoile','lunar-envoy','holy-rainbow','hesychast','cotton-smalls','scorpion']:inspect(case,out)
