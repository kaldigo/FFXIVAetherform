"""Install a verified published plugin and its optional runtime, preserving rollback."""
import argparse,hashlib,json,os,re,shutil,uuid
from pathlib import Path
from zipfile import ZipFile

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def install(plugin,runtime,checksum,appdata,receipt):
    plugin=Path(plugin).resolve();runtime=Path(runtime).resolve();appdata=Path(appdata).resolve()
    expected=Path(checksum).read_text().split();assert expected==[sha(plugin),plugin.name],'Published plugin checksum mismatch'
    with ZipFile(plugin) as zip:
        manifest=json.loads(zip.read('Aetherform.json'));descriptor=json.loads(zip.read('runtime-refit.json'))
        dll_hashes={p:hashlib.sha256(zip.read(p)).hexdigest() for p in zip.namelist() if p.endswith('.dll')}
    assert sha(runtime)==descriptor['package']['sha256'],'Runtime release checksum mismatch'
    version=manifest['AssemblyVersion'];assert re.fullmatch(r'\d+\.\d+\.\d+\.\d+',version)
    plugins=appdata/'XIVLauncher/installedPlugins/Aetherform';config=appdata/'XIVLauncher/pluginConfigs/Aetherform'
    runtime_parent=config/'refit-runtime';runtime_parent.mkdir(parents=True,exist_ok=True);plugins.mkdir(parents=True,exist_ok=True)
    runtime_final=runtime_parent/descriptor['package']['version'];plugin_final=plugins/version
    def within(path,root):
        path=Path(path).resolve();assert path.is_relative_to(Path(root).resolve()),'Install path escaped its intended directory';return path
    def extract(archive,destination):
        with ZipFile(archive) as zip:
            assert zip.testzip() is None
            for entry in zip.infolist():
                within(destination/entry.filename,destination)
                assert ((entry.external_attr>>16)&0xF000)!=0xA000,'Symbolic archive entry rejected'
            zip.extractall(destination)
    # A runtime is activated only after its complete per-file manifest verifies.
    if not (runtime_final/'.ready').exists() or (runtime_final/'.ready').read_text()!=descriptor['package']['sha256']:
        stage=within(runtime_parent/(runtime_final.name+'.building-'+uuid.uuid4().hex),runtime_parent);stage.mkdir()
        try:
            extract(runtime,stage);files=json.loads((stage/'package-manifest.json').read_text())['files']
            for name,expected_sha in files.items():assert sha(within(stage/name,stage))==expected_sha,name
            (stage/'.ready').write_text(descriptor['package']['sha256'])
            if runtime_final.exists():within(runtime_final,runtime_parent).rename(within(runtime_parent/(runtime_final.name+'.previous-'+uuid.uuid4().hex),runtime_parent))
            stage.rename(within(runtime_final,runtime_parent))
        finally:
            if stage.exists():shutil.rmtree(within(stage,runtime_parent))
    already=plugin_final.exists() and all((plugin_final/name).exists() and sha(plugin_final/name)==value for name,value in dll_hashes.items())
    if not already:
        stage=within(plugins/(version+'.building-'+uuid.uuid4().hex),plugins);stage.mkdir()
        try:
            extract(plugin,stage)
            versions=sorted((p for p in plugins.iterdir() if p.is_dir() and re.fullmatch(r'\d+\.\d+\.\d+\.\d+',p.name) and p.name!=version),key=lambda p:tuple(map(int,p.name.split('.'))))
            prior=versions[-1]/'Aetherform.json' if versions else plugins/'missing/Aetherform.json'
            if prior.exists():
                local=json.loads(prior.read_text());local.update(manifest);(stage/'Aetherform.json').write_text(json.dumps(local,indent=2)+'\n')
            if plugin_final.exists():within(plugin_final,plugins).rename(within(plugins/(version+'.previous-'+uuid.uuid4().hex),plugins))
            stage.rename(within(plugin_final,plugins))
        finally:
            if stage.exists():shutil.rmtree(within(stage,plugins))
    for name,value in dll_hashes.items():assert sha(plugin_final/name)==value,name
    assert json.loads((plugin_final/'Aetherform.json').read_text())['AssemblyVersion']==version
    assert (runtime_final/'runtime-refit.json').exists()
    override=config/'runtime-refit.json'
    if override.exists():
        current=json.loads(override.read_text());backend=current.get('backendRoot')
        if backend and Path(backend).resolve().is_relative_to(runtime_parent.resolve()):
            backup=Path(receipt).resolve().with_suffix('.runtime-before.json');shutil.copy2(override,backup)
            # Each loaded DLL must use its own verified backend descriptor.
            # Switching a shared override before reload would let the old DLL
            # consume the new registrations with the old native exporter.
            override.unlink()
    previous=sorted(p.name for p in plugins.iterdir() if p.is_dir() and p.name!=version and re.fullmatch(r'\d+\.\d+\.\d+\.\d+',p.name))
    result=dict(version=version,pluginDirectory=str(plugin_final),runtimeDirectory=str(runtime_final),pluginArchiveSha256=sha(plugin),runtimeArchiveSha256=sha(runtime),installedDllHashes=dll_hashes,previousVersionPreserved=bool(previous),previousVersions=previous,configurationPreserved=True,gameReloadRequired=True)
    Path(receipt).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='installedDllHashes'},indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plugin',required=True);p.add_argument('--runtime',required=True);p.add_argument('--checksum',required=True);p.add_argument('--appdata',default=os.environ['APPDATA']);p.add_argument('--receipt',required=True);a=p.parse_args();install(a.plugin,a.runtime,a.checksum,a.appdata,a.receipt)
