"""Isolate the published source-contact policy without changing the solver."""
from pathlib import Path
import shutil,subprocess,sys,json
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
dest=out/'package-history-control';dest.mkdir()
shutil.copytree(out/'package-v2/runtime',dest/'runtime',ignore=shutil.ignore_patterns('__pycache__'))
changes=[]
for name in ['runtime/refit/native_contact_history.py','tools/zone-analysis/zone_layers.py']:
    data=subprocess.check_output(['git','show','0f8ba0c7943c447777cdacea02f361355d167a8b:'+name],cwd=root)
    for path in [dest/'runtime/engine'/Path(name).name,dest/'runtime/engine'/name]:path.write_bytes(data)
    changes.append(name)
sys.path.insert(0,str(root/'tools'));from build_generic_runtime import finish
finish(dest,'0.4.0.85');(dest/'diagnostic.json').write_text(json.dumps(dict(published=False,diagnosticOnly=True,changedPolicyFiles=changes),indent=2))
job=json.loads((out/'ruffled-dress-v1-job.json').read_text());job.update(package=str(dest/'runtime'),output=str(out/'cases/ruffled-history-control'))
(out/'ruffled-history-control-job.json').write_text(json.dumps(job,indent=2))
