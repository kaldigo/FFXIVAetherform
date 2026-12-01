"""Freeze the validated Windows refit engine into a relocatable release asset."""
import argparse,ast,hashlib,importlib,importlib.metadata,json,os,shutil,subprocess,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(output,version,index_path=None,data_only=False):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);bundle=out/'runtime';engine=bundle/'engine';engine.mkdir(parents=True)
    mapped={};json_files=[]
    def key(p):return os.path.normcase(os.path.abspath(str(p))).casefold()
    def bind_dir(p,dest):mapped[key(p)]=dest
    def add(p,dest=None):
        p=Path(p).resolve();k=key(p)
        if k in mapped:return mapped[k]
        if not p.is_file():raise FileNotFoundError(p)
        dest=dest or Path('data/assets')/(digest(p)[:20]+'-'+p.name)
        mapped[k]=dest;q=engine/dest;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
        if p.suffix=='.json':json_files.append((p,q))
        return dest
    index=json.loads(Path(index_path or ROOT/'outputs/runtime-plugin-standard-layout-v4/analysis-index.json').read_text());entries=[]
    registrations=[]
    for row in index['entries']:
        model=row['model'];cfg=json.loads(Path(row['pipeline']).read_text());analysis=json.loads(Path(row['analysis']).read_text());base=Path('data/analysis')/model
        bind_dir(analysis['constructionSource']['compiled'],base/'compiled')
        for name in ['working.npz','facts.npz','source-relationships.json','summary.json']:
            add(Path(analysis['constructionSource']['compiled'])/name,base/'compiled'/name)
        add(analysis['constructionSource']['denseSource'],base/'dense.npz');add(analysis['constructionSource']['parts'],base/'parts.json')
        for field in analysis['files'].values():add(field['path'])
        add(cfg['snapshot'],base/'snapshot.json');snapshot=json.loads(Path(cfg['snapshot']).read_text());add(snapshot['sourcePath'])
        for field in ['densityReference','bodyAtlas','finalDensityReference']:add(cfg[field])
        assets=Path(cfg['assets']).resolve();bind_dir(assets,base/'materials')
        for p in [assets/'materials.json',assets/'model-hashes.json',*assets.glob('*.constants')]:add(p,base/'materials'/p.name)
        pipeline=add(row['pipeline'],base/'pipeline.json');registration=Path('data/registrations')/(model+'.json')
        entries.append(dict(model=model,sourceSha256=row['sourceSha256'],analysis=registration.as_posix(),pipeline=pipeline.as_posix()))
        registrations.append((analysis,registration))
    def rewrite(value):
        if isinstance(value,dict):return {rewrite(k):rewrite(v) for k,v in value.items()}
        if isinstance(value,list):return [rewrite(v) for v in value]
        if isinstance(value,str):
            if not (':' in value[:3] or value.startswith(('outputs/','outputs\\','../','..\\'))):return value
            try:
                found=mapped.get(key(value));return found.as_posix() if found is not None else value
            except (ValueError,OSError):return value
        return value
    for original,target in json_files:
        data=rewrite(json.loads(original.read_text()))
        if target.name=='pipeline.json':
            for field in ['output','constructionAnalysis','comparisonReference','densityControl']:data.pop(field,None)
            data['reconstructionNormalInput']='neutral'
        target.write_text(json.dumps(data,indent=2)+'\n')
    # Rebased JSON dependencies have new hashes. Recompute their DAG receipts.
    def refresh(value):
        changed=False
        if isinstance(value,dict):
            if isinstance(value.get('inputHashes'),dict):
                for path,sha in list(value['inputHashes'].items()):
                    p=engine/path
                    if p.is_file():
                        actual=digest(p)
                        if sha!=actual:value['inputHashes'][path]=actual;changed=True
            for child in value.values():changed=refresh(child) or changed
        elif isinstance(value,list):
            for child in value:changed=refresh(child) or changed
        return changed
    for _ in range(20):
        changed=False
        for _,target in json_files:
            value=json.loads(target.read_text())
            if refresh(value):target.write_text(json.dumps(value,indent=2)+'\n');changed=True
        if not changed:break
    else:raise ValueError('Portable analysis hash dependencies did not converge')
    for original,relative in registrations:
        data=rewrite(original);target=engine/relative;target.parent.mkdir(parents=True,exist_ok=True)
        for field in data['files'].values():
            resource=engine/field['path'];field['path']=Path(os.path.relpath(resource,target.parent)).as_posix();field['sha256']=digest(resource)
        target.write_text(json.dumps(data,indent=2)+'\n')
    (engine/'analysis-index.json').write_text(json.dumps(dict(schema=1,entries=entries),indent=2)+'\n')
    if data_only:
        files={p.relative_to(engine).as_posix():digest(p) for p in sorted(engine.rglob('*')) if p.is_file()}
        (out/'analysis-manifest.json').write_text(json.dumps(dict(schema=1,version=version,entries=entries,files=files),indent=2)+'\n')
        archive=out/'AFRefitAnalysis.zip'
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as zip:
            for p in sorted(engine.rglob('*')):
                if p.is_file():zip.write(p,p.relative_to(engine).as_posix())
            zip.write(out/'analysis-manifest.json','analysis-manifest.json')
        (out/'receipt.json').write_text(json.dumps(dict(archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,models=[r['model'] for r in entries]),indent=2)+'\n')
        return out
    pending=['run_refit','benchmark_refit_replacement','prepare_native_export','runtime_body'];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);p=ROOT/(name+'.py');shutil.copy2(p,engine/p.name)
        for node in ast.walk(ast.parse(p.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for item in names:
                module=item.split('.')[0]
                if (ROOT/(module+'.py')).is_file():pending.append(module)
    reduction=engine/'tools/density-reduction';reduction.mkdir(parents=True)
    shutil.copy2(ROOT/'tools/density-reduction/simplify.mjs',reduction/'simplify.mjs')
    shutil.copytree(ROOT/'tools/density-reduction/node_modules/meshoptimizer',reduction/'node_modules/meshoptimizer',ignore=shutil.ignore_patterns('*.test.*','benchmark*'))
    python=bundle/'python';python.mkdir();prefix=Path(sys.base_prefix)
    for name in ['python.exe','python310.dll','python3.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt']:shutil.copy2(prefix/name,python/name)
    shutil.copytree(prefix/'DLLs',python/'DLLs',ignore=shutil.ignore_patterns('__pycache__','*.pdb','*.lib'))
    shutil.copytree(prefix/'Lib',python/'Lib',ignore=shutil.ignore_patterns('site-packages','__pycache__','test','tests','idlelib','tkinter','turtledemo','ensurepip','venv'))
    packages=python/'Lib/site-packages';packages.mkdir()
    for name,distribution in [('numpy','numpy'),('scipy','scipy'),('PIL','pillow'),('psutil','psutil')]:
        module=importlib.import_module(name);source=Path(module.__file__).parent
        shutil.copytree(source,packages/source.name,ignore=shutil.ignore_patterns('__pycache__','tests','test','*.pdb'))
        info=Path(importlib.metadata.distribution(distribution)._path);shutil.copytree(info,packages/info.name)
        for lib in source.parent.glob(distribution+'*.libs'):
            if lib.is_dir():shutil.copytree(lib,packages/lib.name,dirs_exist_ok=True)
    # NumPy's public testing assertions import their native helper from here.
    numpy_root=Path(importlib.import_module('numpy').__file__).parent
    shutil.copytree(numpy_root/'_core/tests',packages/'numpy/_core/tests',ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    (python/'python310._pth').write_text('../engine\nDLLs\nLib\nLib/site-packages\nimport site\n')
    native=bundle/'native';native.mkdir();node=Path(shutil.which('node'));shutil.copy2(node,native/'node.exe')
    node_version=subprocess.check_output([str(node),'--version'],text=True).strip()
    shutil.copy2(ROOT/'resources/runtime-licenses'/('node-'+node_version+'-LICENSE.txt'),native/'NODE-LICENSE.txt')
    return finish(out,version,seen,entries)

def finish(output,version,seen=None,entries=None):
    out=Path(output).resolve();bundle=out/'runtime';engine=bundle/'engine'
    seen=seen or {p.stem for p in engine.glob('*.py')}
    entries=entries or json.loads((engine/'analysis-index.json').read_text())['entries']
    node_version=subprocess.check_output([str(bundle/'native/node.exe'),'--version'],text=True).strip()
    shutil.copy2(ROOT/'resources/runtime-licenses'/('node-'+node_version+'-LICENSE.txt'),bundle/'native/NODE-LICENSE.txt')
    settings=dict(schema=1,backendRoot='engine',python='python/python.exe',pythonPaths=[],index='engine/analysis-index.json')
    (bundle/'runtime-refit.json').write_text(json.dumps(settings,indent=2)+'\n')
    receipt=dict(schema=1,version=version,analysisModels=[r['model'] for r in entries],engineModules=sorted(seen),files={p.relative_to(bundle).as_posix():digest(p) for p in sorted(bundle.rglob('*')) if p.is_file() and p.name!='package-manifest.json' and '__pycache__' not in p.parts})
    (bundle/'package-manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    archive=out/'AFRefitRuntime.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as zip:
        for p in sorted(bundle.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:zip.write(p,p.relative_to(bundle).as_posix())
    descriptor=dict(schema=1,package=dict(version=version,url=f'https://github.com/kaldigo/FFXIVAetherform/releases/download/v{version}/AFRefitRuntime.zip',sha256=digest(archive),sources={r['model']:r['sourceSha256'] for r in entries}))
    (out/'runtime-refit.json').write_text(json.dumps(descriptor,indent=2)+'\n')
    (out/'receipt.json').write_text(json.dumps(dict(version=version,archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,analysisModels=receipt['analysisModels']),indent=2)+'\n')
    print(json.dumps(json.loads((out/'receipt.json').read_text()),indent=2),flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--version',required=True);p.add_argument('--finish',action='store_true');p.add_argument('--index');p.add_argument('--data-only',action='store_true');a=p.parse_args()
    if a.finish:finish(a.output,a.version)
    else:build(a.output,a.version,a.index,a.data_only)
