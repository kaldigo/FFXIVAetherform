"""Summarize same-build reconstruction profiles and an exact-output trial probe."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe_profile(folder):
    r=json.loads((folder/'profile.json').read_text());exclusive=defaultdict(float);inclusive=defaultdict(float);linear={}
    for event in r['events']:
        exclusive[event['name']]+=event['exclusiveSeconds'];inclusive[event['name']]+=event['wallSeconds']
    for item in r['linearSolves']:
        value=linear.setdefault(item['stage'],dict(directCalls=0,directSeconds=0.,factorizations=0,factorSeconds=0.,solveCalls=0,solveSeconds=0.,maximumDimension=0,maximumNonzeros=0))
        value['maximumDimension']=max(value['maximumDimension'],item['shape'][0]);value['maximumNonzeros']=max(value['maximumNonzeros'],item['nnz'])
        if item['kind']=='spsolve':value['directCalls']+=1;value['directSeconds']+=item['wallSeconds']
        else:value['factorizations']+=1;value['factorSeconds']+=item['factorSeconds'];value['solveCalls']+=item['solveCalls'];value['solveSeconds']+=item['solveSeconds']
    report=r.get('layerReport',{});is_vector='vector' in report.get('method','')
    raw=folder/'reconstruction';control=np.load(raw/'control.npz');mesh=np.load(raw/'normal-map-reference.npz');coupling=np.load(raw/'coupling.npz');t=mesh['triangles'];rest=control['position'][t];p=coupling['before'][t]
    cross=np.cross(rest[:,1]-rest[:,0],rest[:,2]-rest[:,0]);area=np.linalg.norm(cross,axis=1);ratio=np.einsum('ij,ij->i',np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),cross/area[:,None])/area
    near=mesh['normalMapTargetValid']&(ratio<.0501)
    q=rest[:,[1,2,0]]-rest;quality=2*np.sqrt(3)*area/np.sum(q*q,axis=(1,2))
    result=dict(folder=str(folder),case=r['case'],wallSeconds=r['wallSeconds'],vertices=r['vertices'],triangles=r['triangles'],inputsUnchanged=r['inputsUnchanged'],codeHashes=r['codeHashes'],
        exclusiveSeconds=dict(exclusive),inclusiveSeconds=dict(inclusive),unscopedSetupAndOutputSeconds=r['wallSeconds']-sum(exclusive.values()),linearSolves=linear,
        heightIterations=r['heightReport']['iterations'],minimumHeightAreaRatio=r['heightReport']['minimumMeasuredSignedAreaRatio'],
        heightFacesNearHardAreaFloor=int(near.sum()),heightNativeFacesNearHardAreaFloor=np.unique(mesh['sourceFace'][near]).tolist(),
        baselineTriangleQuality=dict(minimum=float(quality.min()),p1=float(np.percentile(quality,1)),median=float(np.median(quality))),
        clearanceConstraints=report.get('constraints',0),scalarIterations=report.get('scalarAttempt',{}).get('solve',{}).get('iterations',0) if is_vector else report.get('iterations',0),
        scalarFailure=report.get('scalarAttempt',{}).get('reason'),vectorIterations=report.get('iterations',0) if is_vector else 0,vectorPasses=report.get('orientationPasses',0),
        profileSha256=digest(folder/'profile.json'))
    for x in [control,mesh,coupling]:x.close()
    return result


def run(inventory,profiles,trial,output):
    inventory=Path(inventory);profiles=Path(profiles);trial=Path(trial);rows=json.loads(inventory.read_text());study=json.loads((profiles/'study.json').read_text());results=[]
    for j in study['jobs']:
        p=Path(j['output']);r=describe_profile(p);r.update(model=j['model'],method=j['method']);results.append(r)
    assert len(results)==6 and all(r['inputsUnchanged'] for r in results)
    assert all(r['codeHashes']==results[0]['codeHashes'] for r in results),'Profile builds differ'
    data=json.loads((trial/'summary.json').read_text());a,b=data['records'];assert data['inputsUnchanged'] and b['exactlyEqualToProbeBaseline']
    total_excess=sum(r['methods']['adaptive']['seconds']-r['methods']['uniform4']['seconds'] for r in rows)
    top=sorted(rows,key=lambda r:r['methods']['adaptive']['seconds']-r['methods']['uniform4']['seconds'],reverse=True)[:3]
    contribution=sum(r['methods']['adaptive']['seconds']-r['methods']['uniform4']['seconds'] for r in top)/total_excess
    trial_report=dict(folder=str(trial),originalHeightSeconds=a['wallSeconds'],valueOnlyTrialHeightSeconds=b['wallSeconds'],heightSpeedup=a['wallSeconds']/b['wallSeconds'],
        originalObjectiveSeconds=a['objectiveSeconds'],valueOnlyObjectiveSeconds=b['objectiveSeconds'],objectiveCalls=a['objectiveCalls'],trialCalls=a['trialObjectiveCalls'],
        originalTrialSeconds=a['trialObjectiveSeconds'],valueOnlyTrialSeconds=b['trialObjectiveSeconds'],
        exactlyEqualPositions=b['exactlyEqualToProbeBaseline'],maximumPositionDifferenceFromSavedMm=a['maximumPositionDifferenceFromSavedMm'],
        sameAcceptedSteps=a['steps']==b['steps'],minimumAcceptedStepFraction=min(s['alpha'] for s in a['steps']),
        inputsUnchanged=data['inputsUnchanged'],summarySha256=digest(trial/'summary.json'))
    record=dict(schema=1,status='diagnosed-with-isolated-prototype',productionSolverChanged=False,
        fullTenOriginalReconstructionMeanSeconds={k:sum(r['methods'][k]['seconds'] for r in rows)/10 for k in ['uniform2','uniform4','adaptive']},
        adaptiveToUniform4TotalTriangleRatio=sum(r['methods']['adaptive']['triangles'] for r in rows)/sum(r['methods']['uniform4']['triangles'] for r in rows),
        adaptiveToUniform4TotalWitnessRatio=sum(r['methods']['adaptive']['layerConstraints'] for r in rows)/sum(r['methods']['uniform4']['layerConstraints'] for r in rows),
        topThreeContributionToOriginalTimingIncrease=contribution,topThreeModels=[r['model'] for r in top],inventory=rows,sameBuildReconstructionProfiles=results,valueOnlyTrialProbe=trial_report,
        findings=['Additional triangles increase system size, while adaptive allocation places more samples at constrained contacts.','Height integration can stall at the global area floor, repeatedly evaluating entire-mesh trial shapes. Each original trial computes an unused gradient.','Layer clearance needs more iterations on adaptive Etoile; Holy Rainbow pays for a scalar solve that folds faces, then six vector passes.'],
        scope='Original ten-outfit timing records retained. Six targeted same-build reconstruction-only replays include instrumentation and setup/output. They are not new whole-process averages. The value-only trial is a diagnostic copy of the height function; accepted working meshes and production solver source remain unchanged. Extra triangle allocation is not capped and no geometry constraint is relaxed.')
    Path(output).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(trial_report,indent=2));print('TOP THREE',contribution)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',required=True);p.add_argument('--profiles',required=True);p.add_argument('--trial',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.inventory,a.profiles,a.trial,a.output)
