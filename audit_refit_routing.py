"""Check analysis availability and solver plans across an existing input roster."""
import argparse,json
from pathlib import Path
from refit_routing import publish_analysis,inspect_analysis,select_route


def run(study,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);jobs=json.loads(Path(study).read_text())['jobs'];records=[]
    for job in jobs:
        cfg=json.loads((Path(job['folder'])/'config.json').read_text());snapshot=json.loads(Path(cfg['snapshot']).read_text());path=out/(job['model']+'.json');error=None
        try:publish_analysis(cfg['constructionSource'],job['model'],snapshot['sha256'],path)
        except (OSError,ValueError,KeyError) as exc:error=str(exc)
        analysis=inspect_analysis(path if path.exists() else None,job['model'],snapshot['sha256'])
        desired=select_route('runtime',analysis,native_export=True,movement=True);current=select_route('runtime',analysis)
        if analysis.usable:
            assert desired.executableSolver=='analyzed' and desired.density==1
            assert current.executableSolver=='legacy' and current.readinessReason
            custom=[select_route('custom',analysis,factor).record() for factor in (2,4)]
        else:
            assert desired.executableSolver=='legacy';custom=[]
        absent=select_route('runtime',inspect_analysis(None,job['model'],snapshot['sha256']));assert absent.executableSolver=='legacy'
        records.append(dict(model=job['model'],analysisUsable=analysis.usable,analysisReason=analysis.reason,publicationError=error,intendedRuntime=desired.record(),currentRuntime=current.record(),custom=custom))
    report=dict(cases=records,usableAnalysis=sum(r['analysisUsable'] for r in records),total=len(records),allRoutingChecksPassed=True,newRuntimeActivated=False)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',default='outputs/uniform-one-density-ten-v2/study.json');p.add_argument('--output',required=True);a=p.parse_args();run(a.study,a.output)
