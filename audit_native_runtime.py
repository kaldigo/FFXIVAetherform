"""Export and inspect the ten saved fits through the runtime native writer."""
import argparse,json,subprocess,time
from pathlib import Path
from prepare_native_export import prepare
from validate_native_export import validate

def run(study,settings,output):
    root=Path(__file__).resolve().parent;out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    legacy=json.loads(Path(settings).read_text());rows=[]
    for case in sorted(Path(study).iterdir()):
        if not (case/'config.json').exists():continue
        start=time.perf_counter();row=dict(model=case.name)
        try:
            payload=prepare(case,legacy,out/case.name)
            with (out/(case.name+'.log')).open('w') as log:
                subprocess.run(['dotnet',str(root/'tools/runtime-bridge/bin/Debug/net10.0-windows/Bridge.dll'),'--write-analyzed',str(payload)],stdout=log,stderr=subprocess.STDOUT,check=True)
            report=validate(out/case.name,case)
            row.update(status=report['status'],positionMaximumMm=report['nativeReadback']['maximumPositionErrorMm'],seamPositionMaximumMm=report['seamPositionMaximumMm'],seamWeightMaximum=report['seamWeightMaximum'],poseSamples=len(report['poses']))
        except Exception as exc:row.update(status='failed',error=str(exc))
        row['wallSeconds']=time.perf_counter()-start;rows.append(row)
        (out/'report.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--settings',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.study,a.settings,a.output)
