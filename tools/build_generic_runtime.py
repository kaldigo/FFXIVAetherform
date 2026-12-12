"""Build a generic testing runtime: dependencies and shared body assets only."""
import argparse,hashlib,json,shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(base,body,output,version,*,v4_preview=False):
    base=Path(base).resolve();out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    bundle=out/'runtime';engine=bundle/'engine';engine.mkdir(parents=True)
    for name in ('python','native'):
        shutil.copytree(base/name,bundle/name,ignore=shutil.ignore_patterns('__pycache__','.ready'))
    shutil.copytree(base/'engine/tools/density-reduction',engine/'tools/density-reduction',ignore=shutil.ignore_patterns('__pycache__'))
    settings=json.loads((base/'runtime-refit.json').read_text())
    if 'pipeline' in settings:template=json.loads((base/settings['pipeline']).read_text())
    else:
        # Import shared body asset addresses only, never garment registrations.
        row=json.loads((base/'engine/analysis-index.json').read_text())['entries'][0]
        template=json.loads((base/'engine'/row['pipeline']).read_text())
    generic={}
    for name in ('densityReference','bodyAtlas','finalDensityReference'):
        source=base/'engine'/template[name];dest=engine/'data'/source.name;dest.parent.mkdir(exist_ok=True)
        shutil.copy2(source,dest);generic[name]=dest.relative_to(engine).as_posix()
    shutil.copy2(body,engine/'data/zone-body.map.gz')
    generic.update(zoneBodyReference='data/zone-body.map.gz',skinUvConvention='ffxiv-mirrored-skin',reconstructionNormalInput='neutral',densityFactor=1.)
    if v4_preview:
        generic['resolver']='ring-v4'
        if not list((bundle/'python/Lib/site-packages/shapely').glob('lib*.pyd')):
            raise ValueError('V4 requires the Shapely 2.1.2 Windows wheel in the embedded Python site-packages')
    (engine/'data/runtime-pipeline.json').write_text(json.dumps(generic,indent=2)+'\n')
    for p in (ROOT/'runtime/refit').glob('*.py'):shutil.copy2(p,engine/p.name)
    for p in (ROOT/'tools/zone-analysis').glob('zone_*.py'):shutil.copy2(p,engine/p.name)
    shutil.copy2(ROOT/'tools/zone-analysis/garment_zones.py',engine/'garment_zones.py')
    (bundle/'runtime-refit.json').write_text(json.dumps(dict(schema=1,backendRoot='engine',python='python/python.exe',pythonPaths=[],pipeline='engine/data/runtime-pipeline.json'),indent=2)+'\n')
    for p in (ROOT/'runtime/refit').glob('*.json'):shutil.copy2(p,engine/p.name)
    # The job-local solver builds its overlay from these exact, immutable sources.
    for folder in ('runtime/refit','tools/zone-analysis'):
        dest=engine/folder;dest.mkdir(parents=True,exist_ok=True)
        for p in (ROOT/folder).iterdir():
            if p.is_file() and p.suffix in ('.py','.json'):shutil.copy2(p,dest/p.name)
    dependencies=ROOT/'vendor/solver-libraries'
    if not (dependencies/'osqp').is_dir():raise ValueError('Pinned compiled solver dependencies are missing')
    shutil.copytree(dependencies,engine/'solver-libraries',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    finish(out,version)

def finish(output,version):
    out=Path(output).resolve();bundle=out/'runtime'
    manifest=dict(schema=1,version=version,analysis='all-incoming-sources',
                  files={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='package-manifest.json'})
    (bundle/'package-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=out/'AFRefitRuntime.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(bundle).as_posix())
    descriptor=dict(schema=1,package=dict(version=version,
        url=f'https://github.com/kaldigo/FFXIVAetherform/releases/download/testing-runtime-v{version}/AFRefitRuntime.zip',sha256=sha(archive)))
    (out/'runtime-refit.json').write_text(json.dumps(descriptor,indent=2)+'\n');print(json.dumps(descriptor,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','body'):p.add_argument('--'+name)
    for name in ('output','version'):p.add_argument('--'+name,required=True)
    p.add_argument('--finish',action='store_true');p.add_argument('--v4-preview',action='store_true');a=p.parse_args()
    if a.finish:finish(a.output,a.version)
    else:
        if not all((a.base,a.body)):p.error('base and body are required for a fresh bundle')
        build(a.base,a.body,a.output,a.version,v4_preview=a.v4_preview)
