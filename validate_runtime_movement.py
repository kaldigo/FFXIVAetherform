"""Run conversion and compare packed pose behavior on immutable static inputs."""
import argparse,json,subprocess,sys,time
from pathlib import Path
import numpy as np


def validate(mesh_path,converted_path,report_path):
    before=np.load(mesh_path);after=np.load(converted_path);report=json.loads(Path(report_path).read_text())
    for key in ['position','triangles','uv','shadingSourceUv','sourceHighVertex','sourceHighCorner']:
        np.testing.assert_array_equal(before[key],after[key])
    w=after['weights'];assert np.isfinite(w).all() and w.min()>=0
    np.testing.assert_allclose(w.sum(2),1,atol=1e-12);np.testing.assert_allclose(w*255,np.rint(w*255),atol=1e-9)
    poses={}
    for row in report['measurements']:
        if row['candidate'] in ('unchanged','converted'):
            poses.setdefault((row['pose'],row['phase']),{})[row['candidate']]=row
    regressions=[]
    for (pose,phase),rows in poses.items():
        a,b=rows['unchanged'],rows['converted']
        if b['reversedFaces']>a['reversedFaces']:regressions.append(dict(pose=pose,phase=phase,baseline=a['reversedFaces'],converted=b['reversedFaces'],holdout=b['holdout']))
    return dict(payloadRetained=True,weightsByteRepresentable=True,poseSamples=len(poses),orientationCountRegressions=regressions,
                poseCountGatePassed=not regressions,scope='Controlled LBS regression check against packed authored weights on the same AF geometry; no live animation/PHYB acceptance')


def run(study,output,models=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);jobs=json.loads(Path(study).read_text())['jobs'];records=[]
    for job in jobs:
        model=job['model']
        if models and model not in models:continue
        case=Path(job['folder']);folder=out/model;start=time.perf_counter()
        command=[sys.executable,'-u','-c','from trial_movement_conversion import run;import sys;run(*sys.argv[1:])',str(folder),model,str(case/'movement-input'),str(case/'reduction')]
        with (out/(model+'.log')).open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        record=dict(model=model,exitCode=result.returncode,seconds=time.perf_counter()-start)
        if result.returncode==0:
            record['validation']=validate(case/'reduction/mesh.npz',folder/'converted.npz',folder/'report.json')
        else:record['errorTail']=(out/(model+'.log')).read_text()[-2500:]
        records.append(record);(out/'results.json').write_text(json.dumps(records,indent=2)+'\n');print(model,'conversion',result.returncode,round(record['seconds'],2),flush=True)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',default='outputs/uniform-one-density-ten-v2/study.json');p.add_argument('--output',required=True);p.add_argument('--models',nargs='*');a=p.parse_args();run(a.study,a.output,a.models)
