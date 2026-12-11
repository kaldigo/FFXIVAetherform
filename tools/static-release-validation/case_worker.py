"""One isolated packaged-runtime source-to-native static regression case."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import shutil
import sys
import time
import traceback

os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
spec=json.loads(Path(sys.argv[1]).read_text());package=Path(spec['package']);engine=package/'engine'
repo=Path(__file__).resolve().parents[2];workspace=repo.parents[1];output=Path(spec['output'])
output.mkdir(parents=True,exist_ok=False);began=time.perf_counter();timings={};last=began
sys.path[:0]=[str(engine),str(engine/'solver-libraries')]
sys.path.append(str(Path(__file__).resolve().parent))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mark(name):
    global last
    now=time.perf_counter();timings[name]=now-last;last=now
    (output/'progress.json').write_text(json.dumps(dict(stage=name,seconds=now-began)))

report=dict(key=spec['key'],status='running',published=False,installedFitsChanged=False)
try:
    fixture=Path(spec['fixture'])
    cfgpath=next(p for p in [fixture/'config.json',fixture/'output/config.json'] if p.is_file())
    original_cfg=json.loads(cfgpath.read_text())
    config=json.loads((engine/'data/runtime-pipeline.json').read_text())
    for key in ['densityReference','bodyAtlas','finalDensityReference','zoneBodyReference']:config[key]=str(engine/config[key])
    config.update(snapshot=original_cfg['snapshot'],assets=original_cfg['assets'],densityGroups=original_cfg.get('densityGroups',['top']))
    if not Path(config['assets']).is_absolute():config['assets']=str(workspace/'Aetherform Refit Tool'/config['assets'])
    if spec.get('snapshot'):config['snapshot']=spec['snapshot']
    if spec.get('assets'):config['assets']=spec['assets']
    model,variant=spec['key'].split('--v')
    visibility=workspace/'.work/failed-resize-audit/runtime-acceptance/all-real-model-visibility-states.json'
    config['nativeVisibilityStates']=[r for r in json.loads(visibility.read_text())['states'] if r['model']==model and r['variant']==int(variant)]
    inspectpath=next(p for p in [fixture/'inspect.json',fixture/'body/inspect.json',fixture/'output/body/inspect.json'] if p.is_file())
    legacy=json.loads(inspectpath.read_text())
    bodies=next(p for p in [fixture/'native-bodies.json',fixture/'body/native-bodies.json',fixture/'output/native-bodies.json',fixture/'output/body/native-bodies.json'] if p.is_file())
    legacy['nativeBodies']=str(bodies)
    checker=repo/'tools/runtime-source-check/bin/Release/net10.0-windows/Check.dll'
    legacy['library']=str(checker.parent)
    snapshot=json.loads(Path(config['snapshot']).read_text());source=Path(snapshot['sourcePath'])
    if not source.is_absolute():source=Path(config['snapshot']).parent/source
    before={str(p):sha(p) for p in [source,bodies,*map(Path,legacy['targets'].values())]}
    request=dict(schema=1,nativeParent=True,source=str(source),model=model,mode='runtime',density=1,
                 pipeline=config,legacy=legacy,output=str(output/'pipeline'))
    (output/'request.json').write_text(json.dumps(request,indent=2));mark('request_preparation')
    if spec.get('checkpoint') or spec.get('acceptedCase'):
        if spec.get('acceptedCase'):
            previous=json.loads(Path(spec['acceptedCase']).read_text())
            assert previous['status']=='native-export-passed' and previous['geometryResult']['geometryAcceptance']
            cache=Path(previous['geometryCase']);upstream=Path(spec['cachedPackage'])/'engine'
            oldmanifest={p.name:sha(p) for p in upstream.glob('*.py')}
            assert previous['sourceHashes'][str(bodies)]==sha(bodies),'Selected body input changed'
        else:
            cache=Path(spec['checkpoint']);summary=json.loads((cache/'fresh-source-summary.json').read_text())
            assert summary['geometryAcceptance']
            upstream=Path(summary['sourceEngine']);oldmanifest=json.loads((upstream/'private-source-manifest.json').read_text())['files']
            assert sha(cache/'body/native-bodies.json')==sha(bodies),'Cached selected body differs'
        excluded={'runtime_zones.py','prepare_native_export.py','zone_movement_roles.py'}
        policy=spec.get('publishedContactPolicy',{})
        verified=0
        for filename,digest in oldmanifest.items():
            filename=Path(filename).as_posix()
            if '/' in filename or not filename.endswith('.py') or filename in excluded:continue
            if filename in policy:
                assert sha(engine/filename)==policy[filename],filename
                continue
            assert (engine/filename).is_file() and sha(engine/filename)==digest,'Changed upstream stage: '+filename
            verified+=1
        oldconfig=json.loads((cache/'config.json').read_text())
        assert json.loads(Path(oldconfig['snapshot']).read_text())['sha256']==snapshot['sha256']
        pipeline=output/'pipeline';pipeline.mkdir()
        from runtime_solver import bootstrap,configure
        bootstrap(pipeline/'solver-initialization')
        from runtime_body import prepare as prepare_body
        config=prepare_body(config,legacy,pipeline/'body');config['nativeMeshMode']='preserve-1x'
        case=pipeline/'new'/model;geometry=case/'geometry';geometry.mkdir(parents=True)
        for name in ['source.npz','constraint-graph.npz','graph.json','zones.json','geometry-features.json']:
            shutil.copyfile(cache/'geometry'/name,geometry/name)
        (geometry/'reconstruction').mkdir()
        (case/'zones/zone-candidate').mkdir(parents=True)
        for name in ['zone-candidate/mesh.npz','bindings.npz']:
            shutil.copyfile(cache/'zones'/name,case/'zones'/name)
        (case/'config.json').write_text(json.dumps(config,indent=2))
        configure(config,case)
        from runtime_zones import finalize
        saved=json.loads((cache/'zones/result.json').read_text())
        assert saved['geometryAcceptance']
        finalize(config,case,saved)
        if policy:
            from revalidate_static import check
            report['geometryRevalidation']=check(case,config,saved,cache)
        (case/'zones/result.json').write_text(json.dumps(saved,indent=2))
        from prepare_native_export import prepare as prepare_export
        payload=prepare_export(case,legacy,pipeline/'native')
        result=dict(status='native-export-payload',nativePayload=str(payload))
        report['savedStageReuse']=dict(stage='Accepted static fit before local exterior correction and native export',
            source=str(cache),verifiedUpstreamModules=verified,bodyAndSourceExactlyMatched=True,
            hashes={name:sha(cache/name) for name in ['geometry/source.npz','zones/zone-candidate/mesh.npz','zones/bindings.npz']})
    else:
        if spec.get('diagnosticSkipContactPipeline'):
            import analyzed_contact_pipeline
            analyzed_contact_pipeline.install=lambda *args,**kwargs:None
            report['diagnosticOnly']=True
        if spec.get('diagnosticPublishedQpBudget'):
            import reserved_contact_feasibility
            reserved_contact_feasibility.install=lambda:None
            report['diagnosticOnly']=True
        if spec.get('diagnosticSkipStaticContourGroups'):
            import static_contours_in_physical_stage
            static_contours_in_physical_stage.install=lambda *args,**kwargs:[]
            report['diagnosticOnly']=True
        if spec.get('diagnosticSkipCarrierScaffold'):
            import analyzed_contact_pipeline
            prepare_with_carrier=analyzed_contact_pipeline.prepare_contacts
            def prepare_without_carrier(*args,**kwargs):
                import applied_carrier_scaffold
                applied_carrier_scaffold.apply=lambda mesh,zones,face_zone:(dict(mesh),dict(diagnosticCarrierScaffoldOmitted=True))
                return prepare_with_carrier(*args,**kwargs)
            analyzed_contact_pipeline.prepare_contacts=prepare_without_carrier
            report['diagnosticOnly']=True
        if spec.get('diagnosticSkipSourcePreparation'):
            # Diagnostic ablation only. Never a production dispatch/fallback.
            import analyzed_contact_pipeline
            def retain_source(prepared,config,report_folder):
                import numpy as np
                return dict(np.load(Path(prepared)/'source.npz')),json.loads((Path(prepared)/'zones.json').read_text()),dict(diagnosticSourcePreparationOmitted=True)
            analyzed_contact_pipeline.prepare_contacts=retain_source
            report['diagnosticOnly']=True
        from run_refit import execute
        result=execute(request)
    mark('packaged_source_to_payload')
    if result['status']!='native-export-payload':raise RuntimeError(result.get('error',str(result)))
    native=output/'pipeline/native'
    subprocess.run(['dotnet',str(checker),'--write-analyzed',result['nativePayload']],check=True)
    subprocess.run(['dotnet',str(checker),str(native/'fit.mdl'),str(native/'snapshot')],check=True)
    mark('native_export_and_independent_parse')
    import numpy as np
    from reference_surface import load_snapshot,mesh_arrays
    case=output/'pipeline/new'/model
    with np.load(case/'geometry/source.npz') as data:high={k:data[k] for k in data.files}
    with np.load(case/'native-mesh.npz') as data:final={k:data[k] for k in data.files}
    ss,_,originals=load_snapshot(config['snapshot'])
    originals={m['id']:m for m in originals}
    ns,raw,meshes=load_snapshot(native/'snapshot/snapshot.json')
    part=high['sourceMesh'][high['sourceFace']];domain=high['sourceSubmesh'][high['sourceFace']];shaped=high['sourceShapeFace'][high['sourceFace']]>=0
    checks=[]
    for mesh in meshes:
        mid=mesh['id'];ids=np.flatnonzero(part==mid);original=originals[mid]
        domains=list(range(original['subMeshStart'],original['subMeshStart']+original['subMeshCount'])) if original['subMeshCount'] else [-1]
        schedule=sorted(domains,key=lambda d:(0 if np.any(shaped[ids]&(domain[ids]==d)) else 1,int(np.sum(~shaped[ids]&(domain[ids]==d)))))
        order=np.concatenate([np.r_[ids[(domain[ids]==d)&shaped[ids]],ids[(domain[ids]==d)&~shaped[ids]]] for d in schedule])
        p,n,uv,w=mesh_arrays(ns,raw,mesh,ns['tables']['Bones'])
        expected=final['position'][final['triangles'][order]]
        np.testing.assert_equal(p.shape,expected.shape)
        position_error=float(np.linalg.norm(p-expected,axis=2).max(initial=0));uv_error=float(abs(uv-final['uv'][order]).max(initial=0))
        assert all(np.isfinite(x).all() for x in [p,n,uv,w])
        assert position_error<.001 and uv_error<.002,(position_error,uv_error)
        np.testing.assert_allclose(w.sum(2),1,atol=1e-6)
        capacity=8 if 'b0001' in mesh['material'].lower() else 4
        assert (np.count_nonzero(w,axis=2)<=capacity).all()
        checks.append(dict(mesh=mid,triangles=len(p),maximumPositionErrorMm=position_error,maximumUvError=uv_error))
    exported=json.loads((native/'native-report.json').read_text())
    assert all(exported['readback'][k] for k in ['skinUvChannelsVerified','skinColoursVerified','weightsAndSubmeshMasksVerified'])
    assert sha(native/'fit.mdl')==exported['outputSha256']
    for path,digest in before.items():assert sha(path)==digest,'Input changed: '+path
    manifest=json.loads((package/'package-manifest.json').read_text())['files'];imports={}
    for name,module in list(sys.modules.items()):
        if 'engine/'+name+'.py' not in manifest or not getattr(module,'__file__',None):continue
        path=Path(module.__file__).resolve()
        if path.is_relative_to(engine):assert sha(path)==manifest['engine/'+path.relative_to(engine).as_posix()]
        else:assert path.is_relative_to(output/'pipeline/solver-initialization/solver-overlay'),(name,str(path))
        imports[name]=str(path)
    report.update(status='native-export-passed',nativeChecks=checks,geometryCase=str(case),nativeSnapshot=str(native/'snapshot/snapshot.json'),
        nativeModel=str(native/'fit.mdl'),nativeSha256=exported['outputSha256'],sourceHashes=before,verifiedRuntimeImports=imports,
        geometryResult=json.loads((case/'zones/result.json').read_text()),staticCorrection=(json.loads((case/'static-layer-correction.json').read_text()) if (case/'static-layer-correction.json').is_file() else dict(present=False,baselineRuntime=True)),
        triangles=sum(c['triangles'] for c in checks))
    mark('native_contract_validation')
except Exception as error:
    traceback.print_exc();report.update(status='failed',error=str(error))
report.update(seconds=time.perf_counter()-began,timings=timings)
(output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report.get(k) for k in ['key','status','error','seconds','triangles']}),flush=True)
sys.exit(0 if report['status']=='native-export-passed' else 1)
