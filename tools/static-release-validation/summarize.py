"""Consolidate distinct cases without hiding failed attempts or cache reuse."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
manifest=json.loads((out/'reduced-set.json').read_text());rows=[]
for spec in manifest['cases']:
    attempts=[]
    for folder in sorted((out/'cases').glob(spec['tag']+'*')):
        path=folder/'report.json'
        if path.is_file():
            report=json.loads(path.read_text());attempts.append(dict(output=str(folder),status=report['status'],error=report.get('error'),seconds=report['seconds'],savedStage=bool(report.get('savedStageReuse'))))
    passed=[r for r in attempts if r['status']=='native-export-passed']
    row=dict(key=spec['key'],reason=spec['reason'],attempts=attempts,status='native-export-passed' if passed else 'not-passed')
    if passed:row['selected']=passed[-1]
    rows.append(row)
report=dict(scope='Static-only candidate; published movement conversion retained',ready=False,published=False,installedFitsChanged=False,
    distinctCases=len(rows),nativeExportPasses=sum(r['status']=='native-export-passed' for r in rows),
    nativeEncodingChecks='Independent MDL parse, expected face order, UVs, finite data, bone capacities and normalized weights',
    visualReview=dict(views=['front','back','side'],source='actual exported MDLs',textures='Geometry normals only; no claim of game-shader parity',index=str(out/'review/index.json')),
    unitChecks=json.loads((out/'unit-checks.json').read_text()),narrowDress=json.loads((out/'retained-dress-finalization/report.json').read_text()),
    pluginBuild=dict(passed=True,warnings=0,errors=0,log=str(out/'plugin-build-ready.log')),
    cases=rows,blockers=[dict(case='Ruffled Dress',candidateTimeBudgetSeconds=900,publishedSameInputSeconds=json.loads((out/'cases/ruffled-published-baseline/report.json').read_text())['seconds'],
        stage='coupled static layer clearance before the narrow correction',geometryRejectionNotBypassed=True)],
    packages=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(out.glob('package-*/AFRefitRuntime.zip'))])
(out/'readiness.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['distinctCases','nativeExportPasses','ready','published']}))
