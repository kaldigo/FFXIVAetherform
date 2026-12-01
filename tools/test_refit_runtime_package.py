"""Verify the separately published, relocatable refit runtime release asset."""
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from zipfile import ZipFile

archive=Path(sys.argv[1]);root=Path(__file__).resolve().parents[1]
descriptor=json.loads((root/'assets/refit-runtime-release.json').read_text())
assert hashlib.sha256(archive.read_bytes()).hexdigest()==descriptor['package']['sha256']
with tempfile.TemporaryDirectory(prefix='af runtime relocation ') as temporary:
    target=Path(temporary)
    with ZipFile(archive) as zip:
        assert zip.testzip() is None
        for entry in zip.infolist():
            assert (target/entry.filename).resolve().is_relative_to(target.resolve())
        zip.extractall(target)
        for source in (root/'runtime/refit').glob('*.py'):
            packaged=zip.read('engine/'+source.name).decode('utf-8').replace('\r\n','\n')
            assert source.read_text(encoding='utf-8')==packaged,'Runtime source differs from release source: '+source.name
        for source in [*(root/'tools/zone-analysis').glob('zone_*.py'),root/'tools/zone-analysis/garment_zones.py']:
            packaged=zip.read('engine/'+source.name).decode('utf-8').replace('\r\n','\n')
            assert source.read_text(encoding='utf-8')==packaged,'Zone source differs from release source: '+source.name
    manifest=json.loads((target/'package-manifest.json').read_text())
    for name,sha in manifest['files'].items():
        assert hashlib.sha256((target/name).read_bytes()).hexdigest()==sha,name
    expected=descriptor['package']['sources']
    command="import json,numpy,scipy,PIL,psutil;numpy.testing.assert_allclose([1],[1]);from refit_routing import inspect_analysis;r=json.load(open('analysis-index.json'))['entries'];assert {e['model']:e['sourceSha256'] for e in r}=="+repr(expected)+";assert all(inspect_analysis(e['analysis'],e['model'],e['sourceSha256']).usable for e in r);print('Relocated Python imports and all source analysis receipts passed')"
    subprocess.run([str(target/'python/python.exe'),'-c',command],cwd=target/'engine',check=True)
print('Runtime archive hashes, safe paths, isolated imports and analysis registrations passed.')
