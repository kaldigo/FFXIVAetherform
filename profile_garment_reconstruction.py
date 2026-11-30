"""Read-only reconstruction replays with scoped sparse-solver instrumentation."""
import argparse,contextlib,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path


def replay(case,output):
    import numpy as np
    import garment_pipeline as stage
    import reconstruct_normal_map as normal
    import reconstruction_layers as layers
    import reconstruction_layer_vector as vector
    import reconstruction_boundary_curves as boundary
    import garment_contact_contours as contact
    import garment_geometry as geometry
    case=Path(case).resolve();out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((case/'config.json').read_text());g=case/'geometry';events=[];linear=[];stack=[];restores=[]
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs=[g/'prepared/source-reference.npz',g/'prepared/control.npz',g/'analysis.json',Path(cfg['snapshot']),Path(cfg['assets'])/'materials.json']
    hashes={str(p):digest(p) for p in inputs}
    code={p.name:digest(p) for p in Path('.').glob('*.py') if p.name in ['garment_pipeline.py','reconstruct_normal_map.py','reconstruction_layers.py','reconstruction_layer_vector.py','garment_contact_contours.py','reconstruction_boundary_curves.py','garment_geometry.py','reference_surface.py','compare_af_bases.py','profile_garment_reconstruction.py']}
    def replace(module,name,wrapper):
        original=getattr(module,name);setattr(module,name,wrapper(original));restores.append((module,name,original))
    def scope(label):
        def wrap(fn):
            def call(*args,**kwargs):
                event=dict(name=label,parent=stack[-1]['name'] if stack else None,childSeconds=0.);events.append(event);stack.append(event);start=time.perf_counter();cpu=time.process_time()
                try:return fn(*args,**kwargs)
                finally:
                    event.update(wallSeconds=time.perf_counter()-start,cpuSeconds=time.process_time()-cpu);event['exclusiveSeconds']=event['wallSeconds']-event['childSeconds'];stack.pop()
                    if stack:stack[-1]['childSeconds']+=event['wallSeconds']
            return call
        return wrap
    def direct(fn):
        def call(matrix,rhs,*args,**kwargs):
            record=dict(kind='spsolve',stage=stack[-1]['name'] if stack else None,shape=list(matrix.shape),nnz=matrix.nnz);start=time.perf_counter()
            try:return fn(matrix,rhs,*args,**kwargs)
            finally:record['wallSeconds']=time.perf_counter()-start;linear.append(record)
        return call
    def factor(fn):
        def call(matrix,*args,**kwargs):
            record=dict(kind='factorized',stage=stack[-1]['name'] if stack else None,shape=list(matrix.shape),nnz=matrix.nnz,solveCalls=0,solveSeconds=0.);linear.append(record);start=time.perf_counter()
            try:solve=fn(matrix,*args,**kwargs)
            finally:record['factorSeconds']=time.perf_counter()-start
            def apply(*a,**kw):
                tick=time.perf_counter()
                try:return solve(*a,**kw)
                finally:record['solveCalls']+=1;record['solveSeconds']+=time.perf_counter()-tick
            return apply
        return call
    for module,name,label in [(stage,'reconstruction_field','normal-field setup'),(stage,'integrate','normal integration'),(normal,'integrate_height','height solver'),(layers,'reconstruct_layers','layer phase'),(layers,'witnesses','witness construction'),(layers,'closest_surface','witness nearest surface'),(layers,'constrain','scalar clearance'),(vector,'constrain','vector clearance'),(vector,'quadratic','vector quadratic'),(contact,'policy_for','contact policy'),(contact,'reconstruct','contact scaffold'),(boundary,'apply_detected_boundary_curves','free rim scaffold'),(boundary,'apply_boundary_curves','explicit rim scaffold')]:replace(module,name,scope(label))
    for module in [stage,layers,vector]:replace(module,'operator',scope('geometry operator'))
    replace(normal,'spsolve',direct)
    for module in [layers,vector]:replace(module,'factorized',factor)
    start=time.perf_counter();result=dict(case=str(case),inputHashes=hashes,codeHashes=code,threads={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},scope='Same-build reconstruction-only replay from saved prepared mesh and analysis; no density preparation, fit, reduction or movement. Scoped timer overhead included; not a new full-process benchmark.')
    try:
        with (out/'reconstruction.log').open('w') as log,contextlib.redirect_stdout(log):
            mesh=stage.reconstruct(g/'prepared/source-reference.npz',g/'prepared/control.npz',g/'analysis.json',cfg['snapshot'],cfg['assets'],out/'reconstruction',cfg.get('skinBendingWeightMm2',64.),cfg.get('layerSeparation'),cfg.get('reconstructionNormalInput','neutral'))
        result.update(status='passed',vertices=len(mesh['position']),triangles=len(mesh['triangles']))
    except Exception as error:result.update(status='failed',error=str(error),traceback=traceback.format_exc())
    finally:
        result.update(wallSeconds=time.perf_counter()-start,events=events,linearSolves=linear)
        for module,name,original in reversed(restores):setattr(module,name,original)
    result['inputsUnchanged']=hashes=={str(p):digest(p) for p in inputs}
    report=out/'reconstruction/layer-report.json'
    if report.exists():result['layerReport']=json.loads(report.read_text())
    report=out/'reconstruction/solve-height.json'
    if report.exists():result['heightReport']=json.loads(report.read_text())
    (out/'profile.json').write_text(json.dumps(result,indent=2));print(case.name,result['status'],round(result['wallSeconds'],2),flush=True)
    if result['status']!='passed' or not result['inputsUnchanged']:raise SystemExit(1)


def batch(output):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);jobs=[]
    # Different dominant costs: larger height system, many layer iterations,
    # then nonlinear vector fallback. Each sampling pair uses one code build.
    for model in ['c0201e0769_dwn','c0201e0694_top','c0201e0038_top']:
        for method,base in [('uniform4','outputs/proxy-density-ten-v1/4x'),('adaptive','outputs/adaptive-density-ten-v3')]:
            target=out/(model+'-'+method);jobs.append(dict(model=model,method=method,case=str((Path(base)/'new'/model).resolve()),output=str(target)))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.py') if p.name not in ['render_movement_trial.py']}
    (out/'study.json').write_text(json.dumps(dict(jobs=jobs,codeHashes=hashes),indent=2))
    for job in jobs:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in hashes.items()),'Profiling source changed'
        subprocess.run([sys.executable,'-u',__file__,'replay','--case',job['case'],'--output',job['output']],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['replay','batch']);p.add_argument('--case');p.add_argument('--output',required=True);a=p.parse_args()
    if a.mode=='replay':replay(a.case,a.output)
    else:batch(a.output)
