"""Run the corrected reducer and full geometric audit on saved fitted inputs."""
import argparse,json,time
from pathlib import Path
import numpy as np
from garment_simplification import simplify,geometry_audit,refinement_locks


def run(study,output,only=None):
    root=Path(study);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    jobs=json.loads((root/'study.json').read_text())['jobs'];records=[]
    for j in jobs:
        if only and j['model'] not in only:continue
        folder=Path(j['folder']);r=json.loads((folder/'result.json').read_text())
        if not r.get('finalHighMesh'):continue
        cfg=json.loads((folder/'config.json').read_text());g=folder/'geometry';target=out/j['model'];target.mkdir()
        high=np.load(g/'reconstruction/normal-map-reference.npz');mesh=np.load(r['finalHighMesh']);af=np.load(cfg.get('finalDensityReference',cfg['densityReference']))
        attachments=np.load(g/'refit/attachments.npz');analysis=json.loads((g/'analysis.json').read_text());extra=np.array([],int);start=time.perf_counter()
        try:
            for attempt in range(10):
                low,rr=simplify(high,mesh,af,cfg.get('densityGroups'),target/('backend-'+str(attempt+1)),attachments,analysis=analysis,extra_locked=extra)
                audit=geometry_audit(high,mesh,low);update=refinement_locks(high,mesh,low,audit,rr,extra)
                print(j['model'],'audit pass',attempt+1,max(audit['highToReducedMm']['maximum'],audit['reducedToHighMm']['maximum']),flush=True)
                if np.array_equal(extra,update):break
                extra=update
            passed=max(audit['highToReducedMm']['maximum'],audit['reducedToHighMm']['maximum'])<=1. and not rr['novelOrientationFlagFaces']
            report=dict(status='passed' if passed else 'quality-failed',refinementPasses=attempt+1,reduction=rr,audit=audit)
            np.savez_compressed(target/'mesh.npz',**low)
        except ValueError as e:report=dict(status='failed',error=str(e))
        report.update(model=j['model'],wallSeconds=time.perf_counter()-start,scope='Saved-stage correctness check; not a fresh first-use timing.')
        (target/'report.json').write_text(json.dumps(report,indent=2));records.append(report);print(j['model'],report['status'],round(report['wallSeconds'],2),flush=True)
    (out/'summary.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--output',required=True);p.add_argument('--only',nargs='*');a=p.parse_args();run(a.study,a.output,a.only)
