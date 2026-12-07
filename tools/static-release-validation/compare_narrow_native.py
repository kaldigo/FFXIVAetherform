"""Compare actual published-path and corrected MDLs from identical inputs."""
from pathlib import Path
import sys,json,numpy as np
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
engine=out/'package-final/runtime/engine';sys.path[:0]=[str(engine),str(engine/'solver-libraries')]
from reference_surface import load_snapshot,mesh_arrays
reports=[json.loads((out/'cases'/name/'report.json').read_text()) for name in ['ruffled-published-baseline','ruffled-narrow-cold']]
assert reports[0]['sourceHashes']==reports[1]['sourceHashes']
data=[load_snapshot(r['nativeSnapshot']) for r in reports];before,after=data
assert before[0]['tables']['Bones']==after[0]['tables']['Bones']
changes=[]
for a,b in zip(before[2],after[2]):
    assert a['id']==b['id']
    p,n,uv,w=mesh_arrays(before[0],before[1],a,before[0]['tables']['Bones']);q,qn,quv,qw=mesh_arrays(after[0],after[1],b,after[0]['tables']['Bones'])
    np.testing.assert_array_equal(uv,quv);np.testing.assert_array_equal(w,qw)
    changes.append(dict(mesh=a['id'],maximumPositionChangeMm=float(np.linalg.norm(q-p,axis=2).max(initial=0)),uvExactlyUnchanged=True,nativeWeightsExactlyUnchanged=True))
result=dict(passed=True,inputsExactlyMatched=True,meshChanges=changes,published=False)
(out/'narrow-native-comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
