"""Resume immutable measured cases after a disk interruption; purge scratch only."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from garment_analysis import digest
from run_density_study import summarize


WORKSPACE=Path(__file__).resolve().parent


def within(path,root):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root) or not root.is_relative_to(WORKSPACE):raise ValueError('Scratch target escaped task workspace')
    return path


def prune(folder):
    folder=within(folder,WORKSPACE/'outputs');removed=[]
    for p in folder.rglob('*'):
        if not p.is_file():continue
        raw=p.suffix in ['.f32','.u32','.u8'] and any(part.startswith('backend') for part in p.relative_to(folder).parts)
        obj=p.suffix=='.obj' and p.name!='AF-density.obj'
        if raw or obj:
            within(p,folder);removed.append(dict(path=str(p),bytes=p.stat().st_size));p.unlink()
    for result in list(folder.rglob('result.json')):
        try:r=json.loads(result.read_text())
        except (ValueError,OSError):continue
        case=result.parent;geometry=case/'geometry';inputs=case/'movement-input'
        if not inputs.exists() or not r.get('finalHighMesh'):continue
        aliases={'source-reference.npz':geometry/'prepared/source-reference.npz','vanilla-reconstruction.npz':geometry/'reconstruction/normal-map-reference.npz','af-refit.npz':Path(r['finalHighMesh']),'bindings.npz':geometry/'bindings/bindings.npz','attachments.npz':geometry/'refit/attachments.npz'}
        preserved=[]
        for name,original in aliases.items():
            copy=inputs/name
            if copy.exists() and original.exists() and digest(copy)==digest(original):
                within(copy,folder);preserved.append(dict(copy=str(copy),canonical=str(original),sha256=digest(original)));removed.append(dict(path=str(copy),bytes=copy.stat().st_size));copy.unlink()
        if preserved:(inputs/'canonical-inputs.json').write_text(json.dumps(preserved,indent=2)+'\n')
    if removed:
        record=folder/'scratch-cleanup.json';old=json.loads(record.read_text()) if record.exists() else [];old+=removed;record.write_text(json.dumps(old,indent=2)+'\n')
    return sum(r['bytes'] for r in removed)


def run(root):
    root=within(root,WORKSPACE/'outputs');manifest=json.loads((root/'study.json').read_text());events=json.loads((root/'process-times.json').read_text(encoding='utf-8-sig'))['events'];freed=prune(WORKSPACE/'outputs/runtime-replacement-benchmark-v3')+prune(root);print('Scratch bytes reclaimed',freed,flush=True)
    summarize(root)
    for job in manifest['jobs']:
        if (root/'stopped.json').exists():raise RuntimeError('Stopped by user')
        for name,h in manifest['codeHashes'].items():
            if digest(name)!=h:raise RuntimeError('Frozen computational code changed: '+name)
        folder=Path(job['folder']);result=folder/'result.json'
        if result.exists():
            parsed=json.loads(result.read_text())
            if 'totalWallSeconds' not in parsed:raise ValueError('Incomplete case must be archived before retry')
            continue
        tick=time.perf_counter()
        with (folder/'pipeline.log').open('w',encoding='utf-8') as log:
            p=subprocess.run([sys.executable,'-u','benchmark_refit_replacement.py','new-case','--output',job['root'],'--model',job['model']],stdout=log,stderr=subprocess.STDOUT)
        event=dict(model=job['model'],factor=job['factor'],processExitCode=p.returncode,processWallSeconds=time.perf_counter()-tick);events.append(event)
        (root/'process-times.json').write_text(json.dumps(dict(batchWallSeconds=sum(e['processWallSeconds'] for e in events),scope='Sum of per-case measured workers. Disk-full interrupted attempt archived separately, excluded from fitting averages.',events=events),indent=2)+'\n');print(job['model'],job['factor'],p.returncode,round(event['processWallSeconds'],2),flush=True)
        summarize(root);print('Scratch bytes reclaimed',prune(folder),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
