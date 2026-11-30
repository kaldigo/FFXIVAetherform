"""Independently verify original line paths, retained attributes and AF targets."""
import argparse,json
from pathlib import Path
import numpy as np
from garment_analysis import digest
from garment_simplification import lineage_features

def run(root):
    root=Path(root);manifest=json.loads((root/'cases.json').read_text());rows=[]
    af=np.load(Path(manifest['checkpoint'])/'body-correspondence/references/AF-Fitting-reference.npz')
    for case in manifest['cases']:
        folder=Path(manifest['checkpoint'])/'gear'/case['model'];high=np.load(folder/'vanilla-reconstruction.npz');old=np.load(folder/'af-refit.npz');low=np.load(root/case['model']/'mesh.npz');a=json.loads((folder/'analysis.json').read_text());r=json.loads((root/case['model']/'report.json').read_text());n=len(high['position']);kept=low['sourceHighVertex']
        line,_=lineage_features(high,a);assert np.isin(np.flatnonzero(line),kept).all()
        e=np.sort(kept[low['triangles'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2)],axis=1);actual=np.unique(e[:,0]*n+e[:,1]);expected=[]
        for c in a['curves']:
            ids=c['vertices'];expected.extend(zip(ids[:-1],ids[1:]))
            if c['closed'] and len(ids)>1:expected.append((ids[-1],ids[0]))
        e=np.sort(np.asarray(expected,int).reshape(-1,2),axis=1);required=np.unique(e[:,0]*n+e[:,1]);missing=np.setdiff1d(required,actual);assert not len(missing)
        he=np.sort(high['triangles'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);he=he[line[he].all(1)];profile=np.unique(he[:,0]*n+he[:,1]);lost=np.setdiff1d(profile,actual);assert not len(lost)
        corner=low['sourceHighCorner'][low['triangles']]
        np.testing.assert_array_equal(low['position'],old['position'][kept]);np.testing.assert_array_equal(low['uv'],old['uv'].reshape(-1,2)[corner]);np.testing.assert_array_equal(low['weights'],old['weights'].reshape(-1,old['weights'].shape[-1])[corner]);np.testing.assert_array_equal(low['boneNames'],old['boneNames'])
        np.testing.assert_array_equal(low['cornerNativeFace'],high['sourceFace'][corner//3]);np.testing.assert_array_equal(low['cornerNativeBarycentric'],high['sourceBarycentric'][corner//3,corner%3])
        target=np.load(root/case['model']/'movement-targets.npz');binding=np.load(folder/'bindings.npz');f=binding['bodyFace'][kept];b=binding['bodyBary'][kept]
        np.testing.assert_array_equal(target['afTargetFace'],f);np.testing.assert_array_equal(target['afTargetBarycentric'],b);np.testing.assert_allclose(target['afTargetWeights'],np.einsum('ni,nib->nb',b,af['weights'][f]),atol=1e-12);np.testing.assert_array_equal(target['afBoneNames'],af['boneNames']);np.testing.assert_allclose(target['afTargetWeights'].sum(1),1,atol=1e-12)
        assert r['status']=='candidate-for-shape-review';assert r['quality']['novelOrientationFlags']==0;assert all(digest(p)==h for p,h in r['inputHashes'].items())
        rows.append(dict(model=case['model'],protectedOriginalCurveEdges=len(required),missingOriginalCurveEdges=0,originalLineAndProfileMeshEdges=len(profile),lostLineAndProfileMeshEdges=0,originalLineVerticesRetained=True,afMovementTargetsVerified=True,retainedFullUvsWeightsPositionsExact=True,sourceCornerLineageVerified=True,inputHashesVerified=True));print(case['name'],'verified',flush=True)
    assert all(digest(p)==h for p,h in manifest['codeHashes'].items())
    (root/'original-line-and-movement-audit.json').write_text(json.dumps(rows,indent=2)+'\n');return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
