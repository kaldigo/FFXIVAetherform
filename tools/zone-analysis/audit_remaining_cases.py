"""Re-read saved candidates and audit every clothing/skin crossing and attribute."""
import sys,json,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_native_shells import detect as native_detect,counterpart_contact
from zone_shell_coherence import detect
from zone_skin_clearance import skin_pairs
from mesh_crossings import crossing_pairs
from clean_reference import normals
from zone_orientation import audit as orientation_audit

BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
def audit(case,folder):
    folder=Path(folder)/case;r=json.loads((folder/'result.json').read_text());before=dict(np.load(r['beforeMesh']));after=dict(np.load(folder/'trial/mesh.npz'));q0,q=before['position'],after['position'];t=before['triangles'];prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';m=dict(np.load(prep/'source.npz'));p,native=m['position'],m['sourceFace'];report=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];binding=np.load(BASE/'zone-drape-layer-review-v2'/case/'medium/bindings.npz');skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);cf=np.flatnonzero(~skin)
    proof=native_detect(m,report);sp,_=detect(m,fz,report,partial_zone_patches=True);first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3));families={tuple(sorted(map(int,fz[first[v]]))) for v in sp};n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
    def paired(v):return counterpart_contact(proof,int(native[v[0]]),int(native[v[1]])) or (tuple(sorted(map(int,fz[v]))) in families and float(n[v[0]]@n[v[1]])<-.98)
    def keys(v):return {tuple(sorted(map(int,row))) for row in native[v]}
    src=cf[crossing_pairs(p[t[cf]],p[t[cf]],self_faces=t[cf])];baseline=keys(src)
    def contacts(v):
        pairs=cf[crossing_pairs(v[t[cf]],v[t[cf]],self_faces=t[cf])];novel=np.array([x for x in pairs if native[x[0]]!=native[x[1]] and tuple(sorted(map(int,native[x]))) not in baseline],int).reshape(-1,2);independent=np.array([x for x in novel if not paired(x)],int).reshape(-1,2)
        return novel,independent
    all0,c0=contacts(q0);all1,c1=contacts(q);skinbase=keys(skin_pairs(p,t,skin));s0=keys(skin_pairs(q0,t,skin))-skinbase;s1=keys(skin_pairs(q,t,skin))-skinbase
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    valid=np.linalg.norm(cross(q0),axis=1)>1e-10;flip=int((np.sum(cross(q0)[valid]*cross(q)[valid],axis=1)<=0).sum());delta=np.linalg.norm(q-q0,axis=1);skinids=np.unique(t[skin]);uv=binding['uvBackedVertex'];attribute_keys=[k for k in before if k not in ('position','normal')];changed=[k for k in attribute_keys if k not in after or not np.array_equal(before[k],after[k])]
    result=dict(case=case,independentBefore=len(c0),independentAfter=len(c1),independentDensePairs=c1.tolist(),pairedShellContactsAfter=len(all1)-len(c1),newIndependentRegions=[list(x) for x in sorted(keys(c1)-keys(c0))],newSkinRegions=[list(x) for x in sorted(s1-s0)],skinRegionsBefore=len(s0),skinRegionsAfter=len(s1),orientationChanges=flip,maximumMovementMm=float(delta.max(initial=0)),rmsMovementMm=float(np.sqrt(np.mean(delta**2))),skinMovementMm=float(delta[skinids].max(initial=0)),uvMovementMm=float(delta[uv].max(initial=0)),changedAttributes=changed,freshNormals=bool(np.allclose(after['normal'],normals(q,t)[t],atol=1e-9)),beforeMesh=r['beforeMesh'],trialMesh=str((folder/'trial/mesh.npz').resolve()),adopted=r['adopted'])
    proof_orientation=orientation_audit(m,q0,q,binding,report,dict(faceZone=fz));result['orientationEvidence']=proof_orientation
    result['safe']=not(result['newIndependentRegions'] or result['newSkinRegions'] or proof_orientation['unverifiedChanges'] or changed or result['skinMovementMm']>1e-6 or result['uvMovementMm']>1e-6 or not result['freshNormals'])
    (folder/'audit.json').write_text(json.dumps(result,indent=2));print(case,'audit',result['safe'],'contacts',len(c0),'->',len(c1),'new skin',len(result['newSkinRegions']),'flips',flip,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cases',nargs='+',required=True);a.add_argument('--folder',required=True);v=a.parse_args()
    for case in v.cases:audit(case,v.folder)
