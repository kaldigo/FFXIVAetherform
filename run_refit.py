"""One job entry point for legacy fallback and analysis-driven custom refits.

The analyzed native runtime backend is deliberately unavailable until its
movement and MDL export are implemented and validated. Runtime jobs record the
intended analyzed-1x route and execute the existing native backend meanwhile.
"""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from refit_routing import digest,inspect_analysis,select_route,publish_analysis


ROOT=Path(__file__).resolve().parent
ANALYZED_NATIVE_EXPORT=False
ANALYZED_MOVEMENT_VALIDATED=False


def source_info(request):
    source=Path(request['source']).resolve();sha=digest(source);model=request['model']
    if request.get('pipeline'):
        cfg=request['pipeline'];snapshot=json.loads(Path(cfg['snapshot']).read_text())
        original=Path(snapshot['sourcePath']);original=original if original.is_absolute() else Path(cfg['snapshot']).parent/original
        if original.resolve()!=source or snapshot['sha256'].lower()!=sha:raise ValueError('Pipeline snapshot does not describe the requested source')
    return source,model,sha


def plan(request):
    source,model,sha=source_info(request);analysis=inspect_analysis(request.get('analysis'),model,sha)
    route=select_route(request.get('mode','runtime'),analysis,request.get('density'),ANALYZED_NATIVE_EXPORT,ANALYZED_MOVEMENT_VALIDATED)
    return route,analysis,source,model,sha


def execute(request):
    route,analysis,source,model,sha=plan(request);out=Path(request['output']).resolve();out.mkdir(parents=True,exist_ok=False)
    record=dict(schema=1,source=str(source),sourceSha256=sha,model=model,route=route.record(),livePluginUpdated=False,status='running')
    (out/'route.json').write_text(json.dumps(record,indent=2)+'\n')
    try:
        if route.executableSolver=='legacy':
            cfg=dict(request['legacy']);library=Path(cfg['library']).resolve();cfg.update(model=model,library=str(library),source=str(source),output=str(out/'fit.mdl'),report=str(out/'legacy-report.json'),bindings=str(out/'bindings'))
            bridge=ROOT/'tools/runtime-bridge/bin/Debug/net10.0-windows/Bridge.dll'
            if not bridge.exists():raise FileNotFoundError('Build tools/runtime-bridge/Bridge.csproj before executing legacy jobs')
            (out/'legacy-job.json').write_text(json.dumps(cfg,indent=2)+'\n')
            with (out/'run.log').open('w') as log:subprocess.run(['dotnet',str(bridge),str(out/'legacy-job.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((out/'legacy-report.json').read_text());record.update(status=result['status'],finalModel=str(out/'fit.mdl'),outputSha256=result['outputSha256'])
        else:
            if route.mode=='runtime':raise RuntimeError('Analyzed native runtime adapter is not implemented')
            cfg=dict(request['pipeline']);cfg.pop('constructionAnalysis',None);cfg.update(constructionSource=analysis.construction,densityFactor=route.density,output=str(out/'new'/model/'geometry'))
            case=out/'new'/model;case.mkdir(parents=True);(case/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
            command=[sys.executable,'-u',str(ROOT/'benchmark_refit_replacement.py'),'new-case','--output',str(out),'--model',model]
            if request.get('convertMovement',True) is False:command.append('--skip-movement')
            with (out/'run.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((case/'result.json').read_text())
            if result['status']=='failed':raise RuntimeError(result['error'])
            record.update(status='custom-interchange-candidate',candidateStatus=result['status'],finalMesh=result['finalMesh'],highMesh=result['finalHighMesh'],nativeGameExportAvailable=False)
        if digest(source)!=sha:raise RuntimeError('Source model changed during execution')
    except Exception as exc:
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
