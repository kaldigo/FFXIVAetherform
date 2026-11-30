"""Fresh ten-outfit adaptive-density benchmark against the uniform baseline."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def initialize(root, baseline):
    from garment_analysis import digest
    root, baseline = Path(root).resolve(), Path(baseline).resolve()
    root.mkdir(parents=True, exist_ok=False)
    previous = json.loads((baseline / 'study.json').read_text())
    jobs = []
    for old in previous['jobs']:
        if old['factor'] != 4:
            continue
        model = old['model']
        folder = root / 'new' / model
        folder.mkdir(parents=True)
        cfg = json.loads((Path(old['folder']) / 'config.json').read_text())
        cfg['output'] = str(folder / 'geometry')
        cfg.pop('densityControl', None)
        (folder / 'config.json').write_text(json.dumps(cfg, indent=2))
        jobs.append(dict(model=model, name=old['name'], folder=str(folder), factor=4))
    code = root / 'code'
    code.mkdir()
    names = set(subprocess.check_output(['git', 'ls-files', '*.py'], text=True).splitlines())
    names.update(['benchmark_refit_replacement.py', 'run_adaptive_study.py', 'adaptive_work_density.py'])
    hashes = {}
    for name in sorted(names):
        p = Path(name)
        if p.exists():
            dest = code / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            hashes[name] = digest(p)
    for p in Path('tools/density-reduction').glob('*.mjs'):
        dest = code / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        hashes[str(p)] = digest(p)
    manifest = dict(jobs=jobs, baseline=str(baseline), codeHashes=hashes,
        scope='Fresh adaptive 4x sampling for all ten native inputs; same normal-neutral reconstruction, analysis, attachments, fitting, support routing, and final AF-density cap as uniform study. Already-coarser fits retain their sampling instead of being subdivided to a uniform count. Static OBJ endpoint and separate experimental movement attempts; no native game-model writer.')
    (root / 'study.json').write_text(json.dumps(manifest, indent=2))


def case(root, model):
    import numpy as np
    import run_garment_pipeline as pipeline
    import garment_simplification as reduction
    from adaptive_work_density import prepare
    from reference_surface import areas
    from clean_reference import normals
    from benchmark_refit_replacement import new_case

    pipeline.prepare = prepare
    original = reduction.simplify
    def capped(high, mesh, af, groups, work, attachments=None, error_mm=1.25, analysis=None, extra_locked=()):
        selected = np.ones(len(af['triangles']), bool) if groups is None else np.isin(af['group'], groups)
        mean = float(areas(af['position'][af['triangles'][selected]]).mean())
        area = float(areas(mesh['position'][mesh['triangles']]).sum())
        target = max(1, round(area / mean))
        if len(mesh['triangles']) > target:
            return original(high, mesh, af, groups, work, attachments, error_mm, analysis, extra_locked)
        data, features = reduction.prepare_vertices(high, mesh, attachments, analysis, extra_locked)
        tri = data['triangles']
        vertex, corner = data['originalVertex'], data['originalCorner']
        out = dict(position=data['position'], triangles=tri, uv=data['uv'][tri],
            weights=data['weights'][tri], boneNames=mesh['boneNames'], group=data['group'][tri[:,0]],
            material=data['material'][tri[:,0]], sourcePart=data['part'][tri[:,0]],
            surfaceComponent=data['component'][tri[:,0]], shadingSourceUv=data['shadingUv'][tri],
            sourceHighVertex=vertex, sourceHighCorner=corner, lockedVertex=data['locks'].astype(bool),
            normal=normals(mesh['position'], mesh['triangles'])[vertex][tri])
        out['cornerNativeFace'] = high['sourceFace'][corner[tri] // 3]
        out['cornerNativeBarycentric'] = high['sourceBarycentric'][corner[tri] // 3, corner[tri] % 3]
        report = dict(features=features, highVertices=len(mesh['position']), highTriangles=len(tri),
            reducedVertices=len(vertex), reducedTriangles=len(tri), targetTriangles=target,
            measuredAFDensityFactor=len(tri)/area*mean, novelOrientationFlagFaces=[],
            triangleReductionFraction=0., normalMapsBakedIntoGeometry=False,
            backend=dict(mode='Already below final AF density cap; retained adaptive topology'),
            retainedPositionMaximumErrorMm=0., retainedUvMaximumError=0., retainedWeightMaximumError=0.)
        return out, report
    reduction.simplify = capped
    new_case(root, model)


def summarize(root):
    from run_density_study import statistics_
    root = Path(root)
    manifest = json.loads((root / 'study.json').read_text())
    baseline = json.loads((Path(manifest['baseline']) / 'summary.json').read_text())
    rows, stages = [], {}
    for job in manifest['jobs']:
        path = Path(job['folder']) / 'result.json'
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        density = Path(job['folder']) / 'geometry/prepared/density-report.json'
        row = dict(model=job['model'], name=job['name'], status=r['status'],
                   staticSeconds=r.get('staticWallSeconds'), movementSeconds=r['timings'].get('movement-conversion', {}).get('wallSeconds'),
                   movementError=r.get('movementError'), staticMesh=r.get('staticMesh'),
                   workingTriangles=json.loads(density.read_text())['triangles'] if density.exists() else None,
                   finalTriangles=r.get('reduction', {}).get('reducedTriangles'),
                   baseline={str(b['factor'])+'x':dict(staticSeconds=b['staticWallSeconds'], workingTriangles=b['workingTriangles'])
                             for b in baseline['rows'] if b['model']==job['model']})
        rows.append(row)
        if row['staticSeconds'] is not None:
            for name, value in r['timings'].items():
                if name != 'movement-conversion':
                    stages.setdefault(name, []).append(value['wallSeconds'])
    result = dict(status='complete' if len(rows)==len(manifest['jobs']) else 'in-progress',
        completedAttempts=len(rows), completedStaticFits=sum(r['staticSeconds'] is not None for r in rows),
        completedMovement=sum(r['status']=='weighted-mesh-candidate' for r in rows),
        staticSeconds=statistics_([r['staticSeconds'] for r in rows if r['staticSeconds'] is not None]),
        stageSeconds={k:statistics_(v) for k,v in stages.items()}, rows=rows, scope=manifest['scope'])
    (root / 'summary.json').write_text(json.dumps(result, indent=2))


def batch(root):
    from garment_analysis import digest
    from resume_density_study import prune
    root = Path(root).resolve()
    manifest = json.loads((root / 'study.json').read_text())
    events = []
    for job in manifest['jobs']:
        if any(digest(name)!=sha for name,sha in manifest['codeHashes'].items()):
            raise RuntimeError('Frozen adaptive study code changed')
        folder = Path(job['folder'])
        if (folder / 'result.json').exists():
            raise FileExistsError('Do not overwrite measured results')
        start = time.perf_counter()
        with (folder / 'pipeline.log').open('w') as log:
            p = subprocess.run([sys.executable, '-u', __file__, 'case', '--output', str(root), '--model', job['model']], stdout=log, stderr=subprocess.STDOUT)
        events.append(dict(model=job['model'], exitCode=p.returncode, workerSeconds=time.perf_counter()-start))
        (root / 'process-times.json').write_text(json.dumps(events, indent=2))
        summarize(root)
        print(job['model'], p.returncode, round(events[-1]['workerSeconds'],2), 'scratch', prune(folder), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['initialize', 'batch', 'case', 'summary'])
    p.add_argument('--output', required=True)
    p.add_argument('--baseline', default='outputs/proxy-density-ten-v1')
    p.add_argument('--model')
    a = p.parse_args()
    if a.mode=='initialize': initialize(a.output, a.baseline)
    elif a.mode=='batch': batch(a.output)
    elif a.mode=='case': case(a.output, a.model)
    else: summarize(a.output)
