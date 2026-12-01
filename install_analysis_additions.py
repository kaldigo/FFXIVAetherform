"""Install verified analysis data into an existing runtime; never replace engine code."""
import argparse,hashlib,json,os,shutil,zipfile
from pathlib import Path,PurePosixPath

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def install(archive,engine,settings,receipt):
 archive,engine,settings,receipt=map(lambda p:Path(p).resolve(),[archive,engine,settings,receipt]);receipt.mkdir(parents=True,exist_ok=False)
 current=json.loads((engine/'analysis-index.json').read_text());before=sha(engine/'analysis-index.json');shutil.copy2(engine/'analysis-index.json',receipt/'index-before.json')
 if settings.exists():shutil.copy2(settings,receipt/'settings-before.json')
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('analysis-manifest.json'));names=z.namelist();assert len(names)==len(set(n.casefold() for n in names))
  for name in names:
   p=PurePosixPath(name)
   if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:raise ValueError('Unsafe archive path')
  for name,digest in manifest['files'].items():
   if name=='analysis-index.json':continue
   if not name.startswith('data/'):raise ValueError('Data-only package contains engine code')
   data=z.read(name)
   if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Package file hash mismatch')
   target=engine/name
   if target.exists() and sha(target)!=digest:raise ValueError('Existing runtime data would be overwritten: '+name)
  additions=json.loads(z.read('analysis-index.json'))['entries'];existing={e['model']:e for e in current['entries']}
  for entry in additions:
   if entry['model'] in existing and existing[entry['model']]!=entry:raise ValueError('Registration already exists with different data')
   existing[entry['model']]=entry
  for name,digest in manifest['files'].items():
   if name=='analysis-index.json':continue
   target=engine/name;target.parent.mkdir(parents=True,exist_ok=True)
   if not target.exists():target.write_bytes(z.read(name))
   if sha(target)!=digest:raise ValueError('Installed data hash mismatch')
 # Revalidate the exact installed addresses/hashes using the packaged engine.
 import subprocess
 python=engine.parent/'python/python.exe'
 check="import json;from refit_routing import inspect_analysis;d=json.load(open('analysis-index.pending.json'));[(lambda a: (_ for _ in ()).throw(ValueError(a.reason)) if not a.usable else None)(inspect_analysis(e['analysis'],e['model'],e['sourceSha256'])) for e in d['entries']];print('All registrations validated:',len(d['entries']))"
 pending=engine/'analysis-index.pending.json';pending.write_text(json.dumps(dict(schema=1,entries=list(existing.values())),indent=2)+'\n')
 subprocess.run([str(python),'-c',check],cwd=engine,check=True)
 os.replace(pending,engine/'analysis-index.json')
 config=dict(schema=1,backendRoot=str(engine),python=str(python),pythonPaths=[],index=str(engine/'analysis-index.json'));temporary=settings.with_suffix('.analysis.tmp');temporary.write_text(json.dumps(config,indent=2)+'\n');os.replace(temporary,settings)
 record=dict(status='analysis-data-installed',archiveSha256=sha(archive),models=[e['model'] for e in additions],totalRegistrations=len(existing),engineCodeChanged=False,pluginBinariesChanged=False,priorIndexSha256=before,indexSha256=sha(engine/'analysis-index.json'),automaticRefreshSeconds=5)
 (receipt/'receipt.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive');p.add_argument('engine');p.add_argument('settings');p.add_argument('receipt');a=p.parse_args();install(a.archive,a.engine,a.settings,a.receipt)
