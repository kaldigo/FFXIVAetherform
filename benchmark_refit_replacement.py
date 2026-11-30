"""Fresh sequential runtime-replacement benchmark; no saved garment fits reused."""
import argparse,contextlib,json,os,platform,shutil,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def initialize(output):
    import psutil
    from garment_analysis import digest
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);stage=json.loads(Path('static-refit-stage.json').read_text());cases=[]
    for case in stage['cases']:
        model=case['model'];cfg=json.loads((Path(stage['folder'])/'gear'/model/'config-original.json').read_text());snapshot=json.loads(Path(cfg['snapshot']).read_text());source=Path(snapshot['sourcePath'])
        assert digest(source)==snapshot['sha256']
        cfg.pop('densityControl',None);cfg.pop('comparisonReference',None);cfg['output']=str((out/'new'/model/'geometry').resolve());cfg['reconstructionNormalInput']='neutral'
        folder=out/'new'/model;folder.mkdir(parents=True);(folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        cases.append(dict(model=model,name=case['name'],nativeSource=str(source),nativeSha256=snapshot['sha256'],config=str((folder/'config.json').resolve())))
    plugin=ROOT.parent/'FFXIVAetherform'
    selected=json.loads((ROOT.parent/'.work/independent-size-wraps/cases.json').read_text());base=next(c for c in selected['cases'] if c.get('chestOption')=='Small' and c.get('legOption')=='Medium - B')
    old=dict(library=str((out/'old/lib').resolve()),originals=base['originals'],targets=base['targets'],legOptions=[],chestOption='Small',legOption='Medium - B',cases=[])
    for case in cases:
        folder=out/'old'/case['model'];folder.mkdir(parents=True)
        classification=plugin/'classifications'/(case['model']+'.json')
        old['cases'].append(dict(model=case['model'],input=case['nativeSource'],slot='_'+case['model'].split('_')[-1],classification=str(classification) if classification.exists() else None,output=str((folder/'fit.mdl').resolve()),report=str((folder/'timing.json').resolve()),bindings=str((folder/'bindings').resolve())))
    (out/'old/config.json').write_text(json.dumps(old,indent=2)+'\n')
    data=dict(cases=cases,sourceStageManifestHash=digest('static-refit-stage.json'),machine=dict(platform=platform.platform(),logicalCpus=psutil.cpu_count(),physicalCpus=psutil.cpu_count(logical=False),totalRamBytes=psutil.virtual_memory().total),threads=dict(OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),scope='Fresh vanilla inputs; pre-existing body atlas and source construction/classification evidence are input assets. New density preparation, analysis, fitting, reduction and experimental movement attempted. Old exported MDL versus new weighted interchange mesh: not identical deployment endpoints. Rejected bridge experiment excluded.')
    (out/'benchmark.json').write_text(json.dumps(data,indent=2)+'\n')


def new_case(output,model,skip_movement=False):
    import numpy as np,psutil
    import run_garment_pipeline as pipeline
    import garment_pipeline as stages
    from review_garment_batch import proposed_correction
    from garment_simplification import simplify,movement_targets,geometry_audit,refinement_locks,require_reduction_quality
    from reference_surface import write_obj
    from garment_analysis import digest
    from trial_movement_conversion import run as movement
    out=Path(output);folder=out/'new'/model
    if (folder/'result.json').exists():raise FileExistsError('Existing result is immutable')
    stages.safe_correction=proposed_correction
    times={};result=dict(model=model,status='running',timings=times,geometryPolicy='Existing accepted shape-preview correction policy; production acceptance not implied',nativeGameExportAvailable=False)
    def timed(name,fn,*args,**kwargs):
        start=time.perf_counter();cpu=time.process_time()
        try:return fn(*args,**kwargs)
        finally:
            times[name]=dict(wallSeconds=time.perf_counter()-start,cpuSeconds=time.process_time()-cpu,peakProcessWorkingSetBytes=psutil.Process().memory_info().peak_wset)
            (folder/'progress.json').write_text(json.dumps(result,indent=2)+'\n');print(name,round(times[name]['wallSeconds'],2),flush=True)
    for name in ['prepare','analyze','reconstruct','bind','refit','postprocess','deform']:
        fn=getattr(pipeline,name)
        setattr(pipeline,name,lambda *a,_name=name,_fn=fn,**kw:timed(_name,_fn,*a,**kw))
    import garment_automatic_construction as automatic
    import garment_construction_controls as controls
    for module,name,label in [(automatic,'build_policy','construction-analysis'),(controls,'construction_controls','construction-controls')]:
        fn=getattr(module,name);setattr(module,name,lambda *a,_name=label,_fn=fn,**kw:timed(_name,_fn,*a,**kw))
    start=time.perf_counter()
    try:
        manifest=pipeline.run(folder/'config.json');geom=folder/'geometry';cfg=manifest['config'];result['finalHighMesh']=manifest['finalMesh']
        high=dict(np.load(geom/'reconstruction/normal-map-reference.npz'));mesh=dict(np.load(manifest['finalMesh']));binding=np.load(geom/'bindings/bindings.npz');attachments=np.load(geom/'refit/attachments.npz');analysis=json.loads((geom/'analysis.json').read_text());af=np.load(cfg.get('finalDensityReference',cfg['densityReference']));atlas=np.load(cfg['bodyAtlas'])
        reduced_folder=folder/'reduction';reduced_folder.mkdir();extra=np.array([],int);history=[]
        for attempt in range(10):
            low,rr=timed('reduce-'+str(attempt+1),simplify,high,mesh,af,cfg.get('densityGroups'),reduced_folder/('backend-'+str(attempt+1)),attachments,analysis=analysis,extra_locked=extra)
            audit=timed('reduction-check-'+str(attempt+1),geometry_audit,high,mesh,low)
            update=refinement_locks(high,mesh,low,audit,rr,extra);history.append(dict(passNumber=attempt+1,highToLowMaximumMm=audit['highToReducedMm']['maximum'],lowToHighMaximumMm=audit['reducedToHighMm']['maximum'],novelOrientationFlags=len(rr['novelOrientationFlagFaces'])))
            if np.array_equal(extra,update):break
            extra=update
        require_reduction_quality(audit,rr)
        targets=timed('af-movement-targets',movement_targets,low,binding,af,atlas['bodyTriangles']);np.savez_compressed(reduced_folder/'mesh.npz',**low);np.savez_compressed(reduced_folder/'movement-targets.npz',**targets)
        timed('obj-export',write_obj,reduced_folder/'AF-density.obj',low['position'],low['triangles'],low['normal'],low['uv'],low['group'])
        result.update(reduction=rr,reductionAudit=audit,reductionHistory=history,staticMesh=str(reduced_folder/'mesh.npz'),staticWallSeconds=time.perf_counter()-start,staticPeakWorkingSetBytes=psutil.Process().memory_info().peak_wset)
        if skip_movement:
            result.update(status='static-density-trial',finalMesh=str(reduced_folder/'mesh.npz'),movementConversionSkipped=True,totalWallSeconds=time.perf_counter()-start,peakProcessWorkingSetBytes=psutil.Process().memory_info().peak_wset,config=cfg)
            (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(model,result['status'],round(result['totalWallSeconds'],2),flush=True);return
        resources=folder/'movement-input';resources.mkdir()
        mapping={'source-reference.npz':geom/'prepared/source-reference.npz','vanilla-reconstruction.npz':geom/'reconstruction/normal-map-reference.npz','af-refit.npz':Path(manifest['finalMesh']),'bindings.npz':geom/'bindings/bindings.npz','attachments.npz':geom/'refit/attachments.npz','analysis.json':geom/'analysis.json','construction-policy.json':Path(cfg['constructionAnalysis'])}
        for name,p in mapping.items():shutil.copy2(p,resources/name)
        try:
            timed('movement-conversion',movement,folder/'movement',model,resources,reduced_folder)
            result['movementReport']=str(folder/'movement/report.json');result['finalMesh']=str(folder/'movement/converted.npz');result['status']='weighted-mesh-candidate'
        except Exception as exc:
            result.update(status='static-mesh-movement-failed',movementError=str(exc),movementTraceback=traceback.format_exc(),finalMesh=str(reduced_folder/'mesh.npz'))
        result['inputModelHash']=str(high['sourceModelHash']);result['config']=cfg
    except Exception as exc:result.update(status='failed',error=str(exc),traceback=traceback.format_exc())
    result.update(totalWallSeconds=time.perf_counter()-start,peakProcessWorkingSetBytes=psutil.Process().memory_info().peak_wset)
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(model,result['status'],round(result['totalWallSeconds'],2),flush=True)


def batch(output):
    out=Path(output);data=json.loads((out/'benchmark.json').read_text());events=[];start=time.perf_counter()
    for c in data['cases']:
        folder=out/'new'/c['model']
        with (folder/'pipeline.log').open('w',encoding='utf-8') as log:
            tick=time.perf_counter();process=subprocess.run([sys.executable,'-u',__file__,'new-case','--output',str(out),'--model',c['model']],stdout=log,stderr=subprocess.STDOUT)
        events.append(dict(model=c['model'],exitCode=process.returncode,processWallSeconds=time.perf_counter()-tick))
        (out/'new-process-times.json').write_text(json.dumps(dict(batchWallSeconds=time.perf_counter()-start,cases=events),indent=2)+'\n')
        print(c['model'],process.returncode,round(events[-1]['processWallSeconds'],1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['initialize','new-case','new-batch']);p.add_argument('--output',required=True);p.add_argument('--model');p.add_argument('--skip-movement',action='store_true');a=p.parse_args()
    if a.mode=='initialize':initialize(a.output)
    elif a.mode=='new-case':new_case(a.output,a.model,a.skip_movement)
    else:batch(a.output)
