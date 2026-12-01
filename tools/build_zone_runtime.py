"""Build a relocatable testing runtime from the pinned dependency bundle.

Only dependency/data assets are inherited; all executable Python is replaced
from this checkout. Source receipts replace the legacy construction bundles.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(base,corpus,body,output,version):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    bundle=out/'runtime';shutil.copytree(base,bundle,ignore=shutil.ignore_patterns('__pycache__','.ready','package-manifest.json'))
    engine=bundle/'engine'
    for p in (ROOT/'runtime/refit').glob('*.py'):shutil.copy2(p,engine/p.name)
    for p in (ROOT/'tools/zone-analysis').glob('zone_*.py'):shutil.copy2(p,engine/p.name)
    shutil.copy2(ROOT/'tools/zone-analysis/garment_zones.py',engine/'garment_zones.py')
    shutil.copy2(body,engine/'data/zone-body.map.gz')
    index=json.loads((engine/'analysis-index.json').read_text());rows={r['model']:r for r in index['entries']}
    template=json.loads((engine/next(iter(rows.values()))['pipeline']).read_text())
    # Extracted native fixtures include their source materials and textures.
    for case in sorted(Path(corpus).iterdir()):
        source=case/'input/snapshot.json'
        if not source.exists():continue
        snapshot=json.loads(source.read_text());native=Path(snapshot['sourcePath'])
        if not native.is_absolute():native=source.parent/native
        if sha(native)!=snapshot['sha256']:raise ValueError('Changed native fixture: '+str(source))
        model=native.stem.split('-')[-1];dest=engine/'data/zones'/model
        dest.mkdir(parents=True);shutil.copytree(source.parent/'materials',dest/'materials')
        shutil.copy2(native,dest/(model+'.mdl'));snapshot['sourcePath']=str((dest/(model+'.mdl')).relative_to(engine)).replace('\\','/')
        (dest/'snapshot.json').write_text(json.dumps(snapshot))
        cfg={**template,'snapshot':(dest/'snapshot.json').relative_to(engine).as_posix(),
             'assets':(dest/'materials').relative_to(engine).as_posix(),
             'densityGroups':['top' if model.endswith('_top') else 'legs']}
        for field in ('constructionSource','constructionAnalysis','output'):cfg.pop(field,None)
        pipeline=(dest/'pipeline.json').relative_to(engine).as_posix()
        (engine/pipeline).write_text(json.dumps(cfg))
        rows[model]=dict(model=model,sourceSha256=snapshot['sha256'],pipeline=pipeline,
                         analysis='data/registrations/'+model+'.json')
    for row in rows.values():
        cfg_path=engine/row['pipeline'];cfg=json.loads(cfg_path.read_text())
        cfg.update(zoneBodyReference='data/zone-body.map.gz',reconstructionNormalInput='neutral',densityFactor=1.)
        cfg_path.write_text(json.dumps(cfg,indent=2)+'\n')
        receipt=engine/row['analysis'];snapshot=engine/cfg['snapshot'];materials=engine/cfg['assets']/'materials.json'
        import os
        files={key:dict(path=Path(os.path.relpath(p,receipt.parent)).as_posix(),sha256=sha(p))
               for key,p in dict(snapshot=snapshot,materials=materials,bodyReference=engine/'data/zone-body.map.gz').items()}
        receipt.write_text(json.dumps(dict(schema=1,kind='af-zone-source-bundle-v1',model=row['model'],
            sourceSha256=row['sourceSha256'],sourceCompilationReady=True,files=files),indent=2)+'\n')
    entries=sorted(rows.values(),key=lambda r:r['model'])
    (engine/'analysis-index.json').write_text(json.dumps(dict(schema=1,entries=entries),indent=2)+'\n')
    finish(out,version)

def finish(output,version):
    out=Path(output).resolve();bundle=out/'runtime';engine=bundle/'engine'
    entries=json.loads((engine/'analysis-index.json').read_text())['entries']
    manifest=dict(schema=1,version=version,analysisModels=[r['model'] for r in entries],
                  files={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='package-manifest.json'})
    (bundle/'package-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=out/'AFRefitRuntime.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(bundle).as_posix())
    descriptor=dict(schema=1,package=dict(version=version,
        url=f'https://github.com/kaldigo/FFXIVAetherform/releases/download/testing-runtime-v{version}/AFRefitRuntime.zip',
        sha256=sha(archive),sources={r['model']:r['sourceSha256'] for r in entries}))
    (out/'runtime-refit.json').write_text(json.dumps(descriptor,indent=2)+'\n')
    print(json.dumps(descriptor,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','corpus','body'):p.add_argument('--'+name)
    for name in ('output','version'):p.add_argument('--'+name,required=True)
    p.add_argument('--finish',action='store_true')
    a=p.parse_args()
    if a.finish:finish(a.output,a.version)
    else:
        if not all((a.base,a.corpus,a.body)):p.error('base, corpus and body are required for a fresh bundle')
        build(a.base,a.corpus,a.body,a.output,a.version)
