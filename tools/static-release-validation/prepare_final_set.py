from pathlib import Path
import json
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
data=json.loads((out/'reduced-set.json').read_text());policy=json.loads((root/'tools/static-release-validation/contact-policy.json').read_text())
policies={Path(name).name:digest for name,digest in policy['files'].items()}
cold={'ruffled-dress-v1','coatee-v1','swimsuit-top-v1','moonfire-v1'}
for row in data['cases']:
    previous=Path(row['output'])/'report.json';tag=row['tag']
    if tag not in cold:
        row['publishedContactPolicy']=policies
        if not row.get('checkpoint'):
            row.update(acceptedCase=str(previous),cachedPackage=row['package'])
        row['stageCoverage']='Hash-verified saved fit, fresh static contact/finite/orientation audit, new finalization and native export'
    else:row.pop('checkpoint',None)
    row.update(tag=tag+'-final',package=str(out/'package-final/runtime'),output=str(out/'cases'/(tag+'-final')))
    row['job']=str(out/(row['tag']+'-job.json'));Path(row['job']).write_text(json.dumps(row,indent=2))
data['cases'].sort(key=lambda row:({'ruffled-dress-v1-final':0,'coatee-v1-final':1}.get(row['tag'],2)))
(out/'final-set.json').write_text(json.dumps(data,indent=2));print(len(data['cases']))
