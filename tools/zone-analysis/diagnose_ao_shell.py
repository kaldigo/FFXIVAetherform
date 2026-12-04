"""Read-only source shell correspondence evidence for the Ao Dai investigation."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from clean_reference import normals
from compare_af_bases import closest_surface

def main():
    base=ROOT.parent/'Aetherform Refit Tool/outputs';prep=base/'zone-constraint-refits-v5/ao-dai/prepared-source';m=dict(np.load(prep/'source.npz'));p=m['flatPosition'];t=m['triangles'];fz=np.load(prep/'constraint-graph.npz')['faceZone'];w=m['weights'];data=[]
    for z in [10,12]:
        faces=np.flatnonzero(fz==z);ids,inv=np.unique(t[faces],return_inverse=True);inv=inv.ravel();local=inv.reshape(-1,3);n=normals(p[ids],local);first=np.full(len(ids),len(faces)*3,int);np.minimum.at(first,inv,np.arange(len(inv)));wv=w[faces].reshape(-1,w.shape[-1])[first]
        data.append((faces,ids,n,wv))
    records=[]
    for side in range(2):
        faces,ids,n,wv=data[side];hf,hi,hn,hw=data[1-side];distance,hit=cKDTree(p[hi]).query(p[ids]);cos=np.sum(n*hn[hit],axis=1);rig=np.abs(wv-hw[hit]).sum(1);near=distance<.01
        rec=dict(zone=[10,12][side],vertices=len(ids),oppositeZone=[12,10][side],nearCoincident=int(near.sum()),distancePercentiles=np.percentile(distance,[0,50,90,99,100]).tolist(),nearNormalPercentiles=np.percentile(cos[near],[0,10,50,90,100]).tolist(),nearRigPercentiles=np.percentile(rig[near],[0,10,50,90,100]).tolist(),strictMatches=int((near&(cos<-.98)&(rig<.005)).sum()),compatibleMatches=int((near&(cos<-.98)&(rig<.05)).sum()))
        # Spatially interpolate the host rig; nearest-vertex rig comparisons
        # can be misleading when the source tessellations differ.
        sample=np.arange(len(ids));dist,face,bary=closest_surface(p[ids[sample]],p[t[hf]])
        mapped=np.einsum('ni,nij->nj',bary,w[hf[face]]);diff=np.abs(mapped-wv[sample]).sum(1);ht=p[t[hf[face]]];normal=np.cross(ht[:,1]-ht[:,0],ht[:,2]-ht[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-20);opposition=np.sum(n*normal,axis=1)
        good=(dist<.01)&(opposition<-.98)&(diff<.005)
        rec.update(surfaceRigPercentiles=np.percentile(diff[dist<.01],[0,50,90,100]).tolist(),surfaceDistancePercentiles=np.percentile(dist,[0,50,90,99,100]).tolist(),verifiedSurfaceSamples=int(good.sum()),surfaceCoverage=float(good.mean()))
        records.append(rec);print(json.dumps(rec),flush=True)
    out=base/'ao-dai-layer-investigation-v1';out.mkdir(exist_ok=True);(out/'source-correspondence.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':main()
