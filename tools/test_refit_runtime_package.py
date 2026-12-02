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
        assert zip.read('engine/skin-offset-policy.json')==(root/'runtime/refit/skin-offset-policy.json').read_bytes()
    manifest=json.loads((target/'package-manifest.json').read_text())
    for name,sha in manifest['files'].items():
        assert hashlib.sha256((target/name).read_bytes()).hexdigest()==sha,name
    assert 'sources' not in descriptor['package']
    assert not (target/'engine/analysis-index.json').exists()
    assert not list((target/'engine/data').rglob('*.mdl'))
    command="import json,numpy,scipy,PIL,psutil;from pathlib import Path;import runtime_zones,zone_refit;numpy.testing.assert_allclose([1],[1]);c=json.load(open('data/runtime-pipeline.json'));assert all(Path(c[k]).is_file() for k in ('densityReference','bodyAtlas','finalDensityReference','zoneBodyReference'));assert not {'snapshot','assets','constructionSource'}&c.keys();print('Relocated generic runtime imports and shared body assets passed; no gear whitelist')"
    subprocess.run([str(target/'python/python.exe'),'-c',command],cwd=target/'engine',check=True)
print('Runtime archive hashes, safe paths, isolated imports and absence of gear registrations passed.')
