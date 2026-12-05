"""Read-only original-frame check of a rejected trial's orientation changes."""
import sys,json,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_solve import polar

def main(case,folder):
    base=ROOT.parent/'Aetherform Refit Tool/outputs';folder=Path(folder)/case;r=json.loads((folder/'result.json').read_text());m=np.load(base/'zone-constraint-refits-v5'/case/'prepared-source/source.npz');g=np.load(base/'zone-constraint-refits-v5'/case/'prepared-source/constraint-graph.npz');z=json.loads((base/'zone-constraint-refits-v5'/case/'prepared-source/zones.json').read_text());binding=np.load(base/'zone-drape-layer-review-v2'/case/'medium/bindings.npz');a=np.load(r['beforeMesh'])['position'];q=np.load(folder/'trial/mesh.npz')['position'];t=m['triangles'];cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]);n0,n1,src=cross(a),cross(q),cross(m['position']);ids=np.flatnonzero((n0*n1).sum(1)<=0);guide=np.einsum('nij,nj->ni',polar(binding['bodyRotation'][t[ids]].mean(1)),src[ids]);records=[]
    for f,n in zip(ids,guide):
        cosine=lambda x:float(x@n/max(np.linalg.norm(x)*np.linalg.norm(n),1e-20));zone=int(g['faceZone'][f]);records.append(dict(face=int(f),zone=zone,model=z['zones'][zone]['model'],carrier=z['zones'][zone].get('carrier'),beforeCosine=cosine(n0[f]),afterCosine=cosine(n1[f]),areaRatioBefore=float(np.linalg.norm(n0[f])/max(np.linalg.norm(src[f]),1e-20)),areaRatioAfter=float(np.linalg.norm(n1[f])/max(np.linalg.norm(src[f]),1e-20)),centre=a[t[f]].mean(0).tolist()))
    delta=np.linalg.norm(q-a,axis=1);v=int(delta.argmax());info=dict(changedFaces=records,maximumMovedVertex=v,maximumMovementMm=float(delta[v]),beforePosition=a[v].tolist(),afterPosition=q[v].tolist(),incidentZones=np.unique(g['faceZone'][np.isin(t,v).any(1)]).tolist());(folder/'orientation-probe.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--case',required=True);a.add_argument('--folder',required=True);v=a.parse_args();main(v.case,v.folder)
