"""Explain remaining contacts against immutable anchors and native lineage."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_native_shells import detect as native_detect,counterpart_contact
from zone_shell_coherence import detect
from zone_skin_clearance import skin_pairs
from mesh_crossings import crossing_pairs

BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
def diagnose(case,mesh_path,out):
    prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';old=BASE/'zone-drape-layer-review-v2'/case/'medium';m=dict(np.load(prep/'source.npz'));p,t,native=m['position'],m['triangles'],m['sourceFace'];q=np.load(mesh_path)['position'];report=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];binding=np.load(old/'bindings.npz');skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);cf=np.flatnonzero(~skin);source_pairs=cf[crossing_pairs(p[t[cf]],p[t[cf]],self_faces=t[cf])];baseline={tuple(sorted(map(int,v))) for v in native[source_pairs]};allpairs=cf[crossing_pairs(q[t[cf]],q[t[cf]],self_faces=t[cf])];allpairs=np.array([v for v in allpairs if native[v[0]]!=native[v[1]] and tuple(sorted(map(int,native[v]))) not in baseline],int).reshape(-1,2)
    proof=native_detect(m,report);sp,evidence=detect(m,fz,report,partial_zone_patches=True);first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3));families={tuple(sorted(map(int,fz[first[v]]))) for v in sp};normal=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-20)
    fixed=binding['uvBackedVertex'].copy();fixed[np.unique(t[skin])]=True
    for a,b in sp:
        if fixed[a] or fixed[b]:fixed[[a,b]]=True
    records=[]
    for a,b in allpairs:
        if counterpart_contact(proof,int(native[a]),int(native[b])) or (tuple(sorted(map(int,fz[[a,b]]))) in families and normal[a]@normal[b]<-.98):continue
        fa,fb=int(native[a]),int(native[b]);sa,sb=m['sourcePosition'][[fa,fb]];dist=np.linalg.norm(sa[:,None]-sb[None,:],axis=2)
        records.append(dict(denseFaces=[int(a),int(b)],nativeFaces=[fa,fb],zones=fz[[a,b]].tolist(),models=[report['zones'][z]['model'] for z in fz[[a,b]]],vertices=t[[a,b]].tolist(),fixed=fixed[t[[a,b]]].tolist(),uvFixed=binding['uvBackedVertex'][t[[a,b]]].tolist(),nativeSharedCorners=int((dist.min(1)<.01).sum()),nativePartners=proof['partner'][[fa,fb]].tolist(),centre=q[t[[a,b]]].mean((0,1)).tolist()))
    data=dict(case=case,mesh=str(mesh_path),contacts=records,totalRawContacts=len(allpairs));Path(out).write_text(json.dumps(data,indent=2));print(case,'independent',len(records),'both all fixed',sum(np.asarray(r['fixed']).all() for r in records),'one fully fixed',sum(np.asarray(r['fixed']).all(1).any() for r in records),flush=True)
    for r in records[:6]:print(r,flush=True)

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--case',required=True);a.add_argument('--mesh',required=True);a.add_argument('--output',required=True);v=a.parse_args();diagnose(v.case,v.mesh,v.output)
