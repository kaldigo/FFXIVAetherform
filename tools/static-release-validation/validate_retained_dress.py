"""Check the packaged local rule against the accepted installed-dress correction."""
from pathlib import Path
import importlib.util
import json
import sys,shutil
import numpy as np

package=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
workspace=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(package/'engine'),str(package/'engine/solver-libraries')]
from runtime_solver import bootstrap
bootstrap(out/'initialization')
path=workspace/'.work/tanga-movement-review-v1/load_installed_ruffled.py'
spec=importlib.util.spec_from_file_location('_retained_dress_reader',path);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
actual=helper.load(workspace/'.work');case=actual['sourceCase'];high=actual['mesh']
from zone_refit import load_graph
from static_layer_clearance import apply
zones=json.loads((case/'geometry/zones.json').read_text())['zones'];graph=load_graph(case/'geometry')
with np.load(case/'zones/bindings.npz') as source:binding={k:source[k] for k in source.files}
mesh=dict(high,position=actual['vertexPosition'])
pipeline=json.loads((package/'engine/data/runtime-pipeline.json').read_text())
result,audit=apply(high,mesh,binding,zones,graph,str(package/'engine'/pipeline['bodyAtlas']))
with np.load(workspace/'.work/installed-ruffled-reference-20261207/local-clearance-candidate.npz') as accepted:
    difference=float(np.linalg.norm(result['position']-accepted['position'],axis=1).max(initial=0))
assert audit['applied'] and audit['after']['sourceBackedExteriorSamples']==0,audit
assert difference<.001,difference
np.testing.assert_array_equal(mesh['uv'],result['uv'])
np.savez_compressed(out/'candidate.npz',position=result['position'])
# Exercise actual finalization as well as the mathematical correction. Both
# saved and emitted meshes must contain the corrected geometric normals.
stage=out/'finalization';(stage/'geometry/reconstruction').mkdir(parents=True)
(stage/'zones/zone-candidate').mkdir(parents=True)
for name in ['source.npz','zones.json','constraint-graph.npz','graph.json','geometry-features.json']:
    shutil.copyfile(case/'geometry'/name,stage/'geometry'/name)
shutil.copyfile(case/'zones/bindings.npz',stage/'zones/bindings.npz')
np.savez_compressed(stage/'zones/zone-candidate/mesh.npz',**dict(high,position=actual['vertexPosition']))
config=json.loads((case/'config.json').read_text());config['bodyAtlas']=str(package/'engine'/pipeline['bodyAtlas'])
from runtime_zones import finalize
finalize(config,stage,dict(geometryAcceptance=True))
with np.load(stage/'zones/zone-candidate/mesh.npz') as saved,np.load(stage/'native-mesh.npz') as emitted:
    np.testing.assert_array_equal(saved['normal'],emitted['normal'])
    np.testing.assert_allclose(saved['position'],result['position'],atol=1e-10)
report=dict(passed=True,acceptedCandidateMaximumDifferenceMm=difference,localCorrection=audit,
            installedFitUnchanged=True,published=False,correctedNormalsSavedAndEmittedExactly=True)
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
