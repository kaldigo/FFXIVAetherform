"""Verify immutable runtime bytes and the deliberately unchanged conversion."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json,sys
root=Path(__file__).resolve().parents[2];out=Path(sys.argv[1]);runtime=out/'runtime'
sha=lambda value:hashlib.sha256(value).hexdigest()
manifest=json.loads((runtime/'package-manifest.json').read_text());descriptor=json.loads((out/'runtime-refit.json').read_text())
assert descriptor['package']['sha256']==sha((out/'AFRefitRuntime.zip').read_bytes())
with ZipFile(out/'AFRefitRuntime.zip') as archive:
    expected=set(manifest['files'])|{'package-manifest.json'}
    assert set(archive.namelist())==expected
    for name,digest in manifest['files'].items():
        assert sha((runtime/name).read_bytes())==digest,name
        assert sha(archive.read(name))==digest,name
    assert archive.read('package-manifest.json')==(runtime/'package-manifest.json').read_bytes()
scope=json.loads((root/'tools/static-release-validation/static-scope.json').read_text())
for name,digest in scope['publishedConversionHashes'].items():assert sha((root/name).read_bytes())==digest,name
for name in ['prepare_native_export.py','runtime_body.py','zone_movement_roles.py']:
    source=root/'runtime/refit'/name
    if source.is_file():assert (runtime/'engine'/name).read_bytes()==source.read_bytes()
    else:assert not (runtime/'engine'/name).exists(),name
report=dict(passed=True,files=len(manifest['files']),version=manifest['version'],archiveSha256=descriptor['package']['sha256'],publishedMovementRetained=True,published=False)
(out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
