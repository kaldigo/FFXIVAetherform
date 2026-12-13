"""One job entry point for native runtime and analysis-driven custom refits."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from refit_routing import Analysis,digest,inspect_analysis,select_route,publish_analysis


ROOT=Path(__file__).resolve().parent
# Native read-back, packed movement/seam audits and fresh end-to-end export checked.
# This does not assert live Havok or every garment's pose behavior is certified.
ANALYZED_NATIVE_EXPORT=True
ANALYZED_MOVEMENT_VALIDATED=True


def source_info(request):
    source=Path(request['source']).resolve();sha=digest(source);model=request['model']
    if request.get('pipeline'):
        cfg=request['pipeline'];snapshot=json.loads(Path(cfg['snapshot']).read_text())
        original=Path(snapshot['sourcePath']);original=original if original.is_absolute() else Path(cfg['snapshot']).parent/original
        if snapshot['sha256'].lower()!=sha:raise ValueError('Pipeline snapshot does not describe the requested source bytes')
    return source,model,sha


def plan(request):
    source,model,sha=source_info(request)
    if request.get('mode','runtime')=='runtime':
        if not request.get('pipeline',{}).get('zoneBodyReference'):
            raise ValueError('Runtime requires the new source-zone pipeline; no old solver is available')
        analysis=Analysis(True,'runtime-source-analysis',sha,{})
    else:analysis=inspect_analysis(request.get('analysis'),model,sha)
    route=select_route(request.get('mode','runtime'),analysis,request.get('density'),ANALYZED_NATIVE_EXPORT,ANALYZED_MOVEMENT_VALIDATED)
    if route.mode=='runtime' and route.executableSolver!='analyzed':
        raise ValueError('New runtime unavailable: '+route.readinessReason+'; no old solver is available')
    return route,analysis,source,model,sha


def execute(request):
    route,analysis,source,model,sha=plan(request);out=Path(request['output']).resolve();out.mkdir(parents=True,exist_ok=False)
    record=dict(schema=1,source=str(source),sourceSha256=sha,model=model,route=route.record(),livePluginUpdated=False,status='running')
    (out/'route.json').write_text(json.dumps(record,indent=2)+'\n')
    if request.get('nativeParent') and route.executableSolver=='legacy':
        record.update(status='legacy-required');(out/'result.json').write_text(json.dumps(record,indent=2)+'\n');return record
    def legacy_run():
        cfg=dict(request['legacy']);library=Path(cfg['library']).resolve();cfg.update(model=model,library=str(library),source=str(source),output=str(out/'fit.mdl'),report=str(out/'legacy-report.json'),bindings=str(out/'bindings'))
        bridge=ROOT/'tools/runtime-bridge/bin/Debug/net10.0-windows/Bridge.dll'
        if not bridge.exists():raise FileNotFoundError('Build tools/runtime-bridge/Bridge.csproj before executing legacy jobs')
        (out/'legacy-job.json').write_text(json.dumps(cfg,indent=2)+'\n')
        with (out/'legacy.log').open('w') as log:subprocess.run(['dotnet',str(bridge),str(out/'legacy-job.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((out/'legacy-report.json').read_text());record.update(status=result['status'],finalModel=str(out/'fit.mdl'),outputSha256=result['outputSha256'])
    try:
        if route.executableSolver=='legacy':legacy_run()
        else:
            cfg=dict(request['pipeline']);cfg.pop('constructionAnalysis',None);cfg.update(constructionSource=analysis.construction,densityFactor=route.density,output=str(out/'new'/model/'geometry'))
            snapshot=json.loads(Path(cfg['snapshot']).read_text());snapshot['sourcePath']=str(source)
            snapshot_path=out/(model+'.json')
            if cfg.get('zoneBodyReference'):
                import shutil
                snapshot_path=out/'input/snapshot.json';snapshot_path.parent.mkdir()
                (snapshot_path.parent/'materials').mkdir()
                shutil.copyfile(Path(cfg['assets'])/'materials.json',snapshot_path.parent/'materials/materials.json')
            snapshot_path.write_text(json.dumps(snapshot)+'\n');cfg['snapshot']=str(snapshot_path)
            resolver = cfg.get('resolver', 'zones')
            if resolver not in ('zones', 'ring-v4'):
                raise ValueError('Unknown runtime resolver: ' + str(resolver))
            if route.mode=='runtime':
                if resolver == 'zones':
                    from runtime_solver import bootstrap
                    bootstrap(out/'solver-initialization')
                from runtime_body import prepare as prepare_body
                cfg=prepare_body(cfg,request['legacy'],out/'body')
                cfg['nativeMeshMode']='preserve-1x'
            case=out/'new'/model;case.mkdir(parents=True);(case/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
            movement = {}
            if route.mode == 'runtime' and resolver == 'ring-v4':
                from runtime_v4 import run_candidate
                zone_result = run_candidate(cfg, case/'candidate', movement=movement)
                record['geometryMethod'] = 'ring-v4-adaptive'
                record['v4Quality'] = zone_result['quality']
                record['v4Stages'] = zone_result['stages']
                case = case/'candidate'
                record['bodyBinding'] = {k:v for k,v in zone_result['bodyBinding'].items()
                                         if isinstance(v,(str,int,float,bool))}
                (case/'result.json').write_text(json.dumps(dict(status='v4-native-candidate')))
            elif route.mode=='runtime' and cfg.get('zoneBodyReference'):
                from runtime_zones import run as run_zones
                zone_result=run_zones(cfg,case)
                record['geometryMethod']='source-zones-neutral-1x'
                record['bodyBinding']={k:v for k,v in zone_result['bodyBinding'].items() if isinstance(v,(str,int,float,bool))}
            else:
                command=[sys.executable,'-u',str(ROOT/'benchmark_refit_replacement.py'),'new-case','--output',str(out),'--model',model]
                if route.mode=='runtime' or request.get('convertMovement',True) is False:command.append('--skip-movement')
                with (out/'run.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((case/'result.json').read_text())
            if result['status']=='failed':raise RuntimeError(result['error'])
            if route.mode=='runtime':
                from prepare_native_export import prepare as prepare_export
                payload=prepare_export(case,request['legacy'],out/'native', movement=movement)
                if request.get('nativeParent'):
                    record.update(status='native-export-payload',nativePayload=str(payload.resolve()))
                    if digest(source)!=sha:raise RuntimeError('Source model changed during execution')
                    (out/'result.json').write_text(json.dumps(record,indent=2)+'\n');return record
                bridge=ROOT/'tools/runtime-bridge/bin/Debug/net10.0-windows/Bridge.dll'
                with (out/'native.log').open('w') as log:subprocess.run(['dotnet',str(bridge),'--write-analyzed',str(payload)],stdout=log,stderr=subprocess.STDOUT,check=True)
                native=json.loads((out/'native/native-report.json').read_text());path=out/'native/fit.mdl'
                if native['sourceSha256']!=sha or digest(path)!=native['outputSha256'] or not native['readback']['weightsAndSubmeshMasksVerified']:raise ValueError('Native output did not pass read-back')
                record.update(status='exported-game-model',finalModel=str(path),outputSha256=native['outputSha256'],nativeGameExportAvailable=True,movementMethod=native['movementMethod'])
            else:record.update(status='custom-interchange-candidate',candidateStatus=result['status'],finalMesh=result['finalMesh'],highMesh=result['finalHighMesh'],nativeGameExportAvailable=False)
        if digest(source)!=sha:raise RuntimeError('Source model changed during execution')
    except Exception as exc:
        if route.mode=='runtime' and route.executableSolver=='analyzed':
            record.update(analyzedFailure=str(exc),status='failed',error=str(exc),oldSolverUsed=False)
            (out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
            if not request.get('nativeParent'):raise
            return record
        else:
            record.update(status='failed',error=str(exc));(out/'result.json').write_text(json.dumps(record,indent=2)+'\n');raise
    (out/'result.json').write_text(json.dumps(record,indent=2)+'\n');return record


def from_pipeline(config,legacy,output,mode='runtime',density=None):
    cfg=json.loads(Path(config).read_text());snapshot=json.loads(Path(cfg['snapshot']).read_text());source=Path(snapshot['sourcePath']);source=source if source.is_absolute() else Path(cfg['snapshot']).parent/source
    model=Path(cfg['snapshot']).stem;out=Path(output).resolve()
    request=dict(schema=1,model=model,source=str(source.resolve()),mode=mode,output=str(out),pipeline=cfg,legacy=json.loads(Path(legacy).read_text()))
    if density is not None:request['density']=density
    return request


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('plan','run'):
        q=sub.add_parser(name);q.add_argument('request')
    q=sub.add_parser('bundle-analysis');q.add_argument('--config',required=True);q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='bundle-analysis':
        cfg=json.loads(Path(a.config).read_text());snapshot=json.loads(Path(cfg['snapshot']).read_text());model=Path(cfg['snapshot']).stem
        result=publish_analysis(cfg['constructionSource'],model,snapshot['sha256'],a.output)
    else:
        request=json.loads(Path(a.request).read_text())
        if request.get('schema')!=1:raise ValueError('Unsupported job schema')
        result=execute(request) if a.command=='run' else plan(request)[0].record()
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
