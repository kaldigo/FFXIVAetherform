"""Package only the accepted local correction on the published runtime."""
from pathlib import Path
import shutil,sys,json,hashlib
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
base=Path(sys.argv[1]);dest=out/'package-narrow';dest.mkdir()
shutil.copytree(base,dest/'runtime',ignore=shutil.ignore_patterns('__pycache__','.ready'))
files=['runtime_zones.py','static_layer_clearance.py','local_layer_relationships.py','local_sheet_clearance.py','sheet_exposure.py','triangle_ray_tree.py']
for name in files:
    data=(root/'runtime/refit'/name).read_bytes()
    for path in [dest/'runtime/engine'/name,dest/'runtime/engine/runtime/refit'/name]:path.write_bytes(data)
sys.path.insert(0,str(root/'tools'));from build_generic_runtime import finish
finish(dest,'0.4.0.85')
(dest/'scope.json').write_text(json.dumps(dict(baseRuntime='0.4.0.66',changedFiles=files,broaderStaticEngineChangesIncluded=False,published=False),indent=2))
job=json.loads((out/'ruffled-dress-v1-job.json').read_text());job.update(package=str(dest/'runtime'),output=str(out/'cases/ruffled-narrow-cold'))
(out/'ruffled-narrow-cold-job.json').write_text(json.dumps(job,indent=2))
