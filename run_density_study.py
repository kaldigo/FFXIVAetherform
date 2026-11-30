"""Fresh first-fit runs of all ten outfits at selected proxy work densities."""
import argparse,json,os,platform,shutil,statistics,subprocess,sys,time
from pathlib import Path


def initialize(root,proxy,factors=(2,4)):
    import numpy as np,scipy,psutil
    from garment_analysis import digest
    root=Path(root)
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True);stage=json.loads(Path('static-refit-stage.json').read_text());proxy=Path(proxy).resolve();report=json.loads((proxy.parent/'report.json').read_text())
    if not report['sampledShapePassed']:raise ValueError('Density proxy did not pass its sampled shape check')
    factors=list(factors)
    if not factors or len(set(factors))!=len(factors) or any(f<=0 for f in factors):raise ValueError('Use distinct positive density factors')
    jobs=[];cases=stage['cases']
    for i,case in enumerate(cases):
        for factor in (factors if i%2==0 else factors[::-1]):
            model=case['model'];folder=root/(str(factor)+'x')/'new'/model;folder.mkdir(parents=True);cfg=json.loads((Path(stage['folder'])/'gear'/model/'config-original.json').read_text());cfg.pop('densityControl',None);cfg.pop('comparisonReference',None);cfg['finalDensityReference']=cfg['densityReference'];cfg['densityReference']=str(proxy);cfg['densityFactor']=float(factor);cfg['output']=str((folder/'geometry').resolve());cfg['reconstructionNormalInput']='neutral'
            (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');snapshot=json.loads(Path(cfg['snapshot']).read_text());assert digest(snapshot['sourcePath'])==snapshot['sha256']
            jobs.append(dict(model=model,name=case['name'],factor=factor,folder=str(folder.resolve()),root=str((root/(str(factor)+'x')).resolve()),nativeModelHash=snapshot['sha256']))
    files=set(subprocess.check_output(['git','ls-files','*.py'],text=True).splitlines())|{'benchmark_refit_replacement.py','fitting_density_proxy.py','run_density_study.py'}
    code=root/'code';code.mkdir()
    for name in files:
        p=Path(name)
        if p.exists():dest=code/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    for name in ['simplify.mjs','simplify_proxy.mjs','package.json','package-lock.json']:
        dest=code/'tools/density-reduction'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(Path('tools/density-reduction')/name,dest)
    manifest=dict(status='initialized',jobs=jobs,proxy=str(proxy),proxyHash=digest(proxy),proxyReport=report,codeHashes={str(p.relative_to(code)):digest(p) for p in code.rglob('*') if p.is_file()},machine=dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,logicalCpus=psutil.cpu_count(),physicalCpus=psutil.cpu_count(logical=False),totalRamBytes=psutil.virtual_memory().total),threadEnvironment={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},scope='Fresh vanilla source reads, density calibration and subdivision, current analysis, neutral reconstruction, bindings, fit, cleanup, support routing, reduction to FULL AF density and OBJ export. Separate experimental movement attempts. No prepared garment meshes or reconstruction results reused. Precomputed body atlas and source construction evidence remain input resources. Rejected bridge trial excluded. Resolution order alternates per outfit. Native game-model export is not implemented by this prototype.')
    (root/'study.json').write_text(json.dumps(manifest,indent=2)+'\n')


def batch(root):
    from garment_analysis import digest
    root=Path(root);manifest=json.loads((root/'study.json').read_text());events=[];start=time.perf_counter()
    for job in manifest['jobs']:
        if (root/'stopped.json').exists():raise RuntimeError('Study stopped by user')
        if any(digest(Path(name))!=h for name,h in manifest['codeHashes'].items()):raise RuntimeError('Frozen code changed; retain results and create a new study')
        folder=Path(job['folder'])
        if (folder/'result.json').exists():raise FileExistsError('An existing run would be overwritten')
        tick=time.perf_counter()
        with (folder/'pipeline.log').open('w',encoding='utf-8') as log:
            p=subprocess.run([sys.executable,'-u','benchmark_refit_replacement.py','new-case','--output',job['root'],'--model',job['model']],stdout=log,stderr=subprocess.STDOUT)
        events.append(dict(model=job['model'],factor=job['factor'],processExitCode=p.returncode,processWallSeconds=time.perf_counter()-tick))
        (root/'process-times.json').write_text(json.dumps(dict(batchWallSeconds=time.perf_counter()-start,events=events),indent=2)+'\n');print(job['model'],str(job['factor'])+'x',p.returncode,round(events[-1]['processWallSeconds'],2),flush=True)
        summarize(root)
        from resume_density_study import prune
        print('Scratch bytes reclaimed',prune(folder),flush=True)


def statistics_(values):
    if not values:return dict(count=0)
    return dict(count=len(values),mean=statistics.mean(values),median=statistics.median(values),minimum=min(values),maximum=max(values))


def summarize(root):
    root=Path(root);manifest=json.loads((root/'study.json').read_text());rows=[]
    for j in manifest['jobs']:
        p=Path(j['folder'])/'result.json'
        if not p.exists():continue
        r=json.loads(p.read_text());row=dict(model=j['model'],name=j['name'],factor=j['factor'],status=r['status'],staticWallSeconds=r.get('staticWallSeconds'),totalAttemptWallSeconds=r['totalWallSeconds'],staticPeakWorkingSetBytes=r.get('staticPeakWorkingSetBytes'),movementSeconds=r['timings'].get('movement-conversion',{}).get('wallSeconds'),movementCompleted=r['status']=='weighted-mesh-candidate',movementError=r.get('movementError'),staticMesh=r.get('staticMesh'),timings=r['timings'])
        d=Path(j['folder'])/'geometry/prepared/density-report.json'
        if d.exists():row['workingTriangles']=json.loads(d.read_text())['triangles']
        if 'reduction' in r:
            row.update(finalTriangles=r['reduction']['reducedTriangles'],finalAFDensityFactor=r['reduction']['measuredAFDensityFactor'],reductionMaximumSampledErrorMm=max(r['reductionAudit']['highToReducedMm']['maximum'],r['reductionAudit']['reducedToHighMm']['maximum']),novelReductionOrientationFlags=len(r['reduction']['novelOrientationFlagFaces']))
        rows.append(row)
    groups={}
    for factor in sorted(set(j['factor'] for j in manifest['jobs'])):
        selected=[r for r in rows if r['factor']==factor];complete=[r for r in selected if r.get('staticWallSeconds') is not None];stages={}
        for row in complete:
            collapsed={}
            for name,value in row['timings'].items():
                if name=='movement-conversion':continue
                if name.startswith('reduction-check-'):name='reduction-checks'
                elif name.startswith('reduce-'):name='reduction'
                collapsed[name]=collapsed.get(name,0)+value['wallSeconds']
            for name,value in collapsed.items():stages.setdefault(name,[]).append(value)
        groups[str(factor)+'x']=dict(attempts=len(selected),completedStaticFits=len(complete),completedMovement=sum(r['movementCompleted'] for r in selected),staticSeconds=statistics_([r['staticWallSeconds'] for r in complete]),staticMemoryBytes=statistics_([r['staticPeakWorkingSetBytes'] for r in complete]),stageSeconds={k:statistics_(v) for k,v in stages.items()})
    result=dict(status='complete' if len(rows)==len(manifest['jobs']) else 'in-progress',completedAttempts=len(rows),groups=groups,rows=rows,scope=manifest['scope'],timingNote='First-use file-based prototype. Static totals end at the nominal full-AF-density cap and OBJ export; already-coarser topology is retained. Experimental movement attempts are separate. Failed movement times are not usable-fit generation times. No render or independent audit runs overlap the timed batch.')
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['initialize','batch','summary']);p.add_argument('--output',required=True);p.add_argument('--proxy',default='outputs/fitting-density-proxy-v5/fitting-density-reference.npz');p.add_argument('--factors',nargs='+',type=int,default=[2,4]);a=p.parse_args()
    if a.mode=='initialize':initialize(a.output,a.proxy,a.factors)
    elif a.mode=='batch':batch(a.output)
    else:print(json.dumps(summarize(a.output)['groups'],indent=2))
