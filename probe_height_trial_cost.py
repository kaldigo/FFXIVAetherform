"""A/B a diagnostic-only value evaluation; production reconstruction is unchanged."""
import argparse,contextlib,functools,hashlib,inspect,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
import reconstruct_normal_map as normal
from garment_geometry import operator


def run(case,output):
    case=Path(case).resolve();out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);g=case/'geometry';cfg=json.loads((case/'config.json').read_text())
    inputs=[g/'analysis.json',g/'reconstruction/control.npz',g/'reconstruction/normal-map-reference.npz',g/'reconstruction/coupling.npz']
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();hashes={str(p):digest(p) for p in inputs}
    analysis=json.loads(inputs[0].read_text());control=np.load(inputs[1]);reference=np.load(inputs[2]);coupling=np.load(inputs[3]);v=control['position'];t=control['triangles']
    L,mass=operator(v,t[np.asarray(analysis['skinFace'],int)]);regularizer=cfg.get('skinBendingWeightMm2',64.)*(L.T@diags(1/mass)@L)
    original=inspect.getsource(normal.integrate_height);common=original.replace('    def objective(x):','    @_probe_objective\n    def objective(x,gradient_required=True):')
    assert common!=original
    common=common.replace('trial_energy,_=objective(trial[ids]/scale)','trial_energy,_=objective(trial[ids]/scale,False)')
    common=common.replace('fun=objective(height[ids]/scale)[0]','fun=objective(height[ids]/scale,False)[0]')
    common=common.replace('    for nit in range(41):','    for nit in range(41):\n        _probe_iteration[0]=nit')
    common=common.replace("        print('normal solve Newton'","        _probe_steps.append(dict(iteration=nit+1,alpha=alpha,maximumStepMm=max_step))\n        print('normal solve Newton'")
    variant=common.replace('base=float(h@(matrix@h)-2*h@rhs);gradient=2*(matrix@h-rhs)','base=float(h@(matrix@h)-2*h@rhs)')
    variant=variant.replace('        coeff=np.zeros(len(t));','        if not gradient_required:return float(energy),None\n        gradient=2*(matrix@h-rhs)\n        coeff=np.zeros(len(t));')
    assert variant!=common and 'if not gradient_required' in variant
    records=[];baseline=None
    for label,source in [('original-evaluation',common),('value-only-trials',variant)]:
        calls=[];steps=[];iteration=[-1]
        def instrument(fn):
            @functools.wraps(fn)
            def evaluate(*args,**kw):
                tick=time.perf_counter()
                try:return fn(*args,**kw)
                finally:calls.append(dict(iteration=iteration[0],gradientRequested=kw.get('gradient_required',args[1] if len(args)>1 else True),seconds=time.perf_counter()-tick))
            return evaluate
        scope=dict(normal.__dict__,_probe_objective=instrument,_probe_steps=steps,_probe_iteration=iteration)
        (out/(label+'.py')).write_text(source);exec(compile(source,str(out/(label+'.py')),'exec'),scope)
        tick=time.perf_counter()
        with (out/(label+'.log')).open('w') as log,contextlib.redirect_stdout(log):
            p=scope['integrate_height'](v,t,reference['normalMapTarget'],reference['normalMapTargetValid'],coupling['direction'],.0001,out/(label+'.npy'),np.asarray(analysis['reconstructionProtectedVertices'],int),regularizer)
        seconds=time.perf_counter()-tick
        if baseline is None:baseline=p
        record=dict(method=label,wallSeconds=seconds,objectiveCalls=len(calls),trialObjectiveCalls=sum(not x['gradientRequested'] for x in calls),objectiveSeconds=sum(x['seconds'] for x in calls),trialObjectiveSeconds=sum(x['seconds'] for x in calls if not x['gradientRequested']),
            maximumPositionDifferenceFromSavedMm=float(np.linalg.norm(p-coupling['before'],axis=1).max()),maximumPositionDifferenceFromProbeBaselineMm=float(np.linalg.norm(p-baseline,axis=1).max()),exactlyEqualToProbeBaseline=bool(np.array_equal(p,baseline)),steps=steps,objectiveEvaluations=calls)
        records.append(record);(out/(label+'-report.json')).write_text(json.dumps(record,indent=2));print(label,seconds,'calls',len(calls),'trial seconds',record['trialObjectiveSeconds'],'position delta',record['maximumPositionDifferenceFromProbeBaselineMm'],flush=True)
    result=dict(case=str(case),inputHashes=hashes,inputsUnchanged=hashes=={str(p):digest(p) for p in inputs},productionSourceSha256=digest(Path(normal.__file__)),records=records,
        scope='Isolated height solve on saved reconstruction inputs. Value-only trials omit only gradients that the caller discards; production functions are never modified. Includes diagnostic timer overhead. This is not a full-outfit timing.')
    (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.case,a.output)
