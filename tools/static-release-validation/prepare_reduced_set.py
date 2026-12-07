"""Choose distinct construction and failure coverage for the static release."""
from pathlib import Path
import json
import subprocess

ROOT=Path(__file__).resolve().parents[2];WORK=ROOT.parent;workspace=WORK.parent
OUT=WORK/'af-static-release-validation-20261207';package=OUT/'package-v1/runtime'
inventory=WORK/'aetherloom-design-refit-cases/runtime-inventory-v58'
live=WORK/'live-reported-clipping-20261205'
rows=[
 ('c0201e0049_top--v6','swimsuit-top-v1','Skin-tight cups, exposed skin and neckline; previous static decline',None),
 ('c0201e0038_top--v6','coatee-v1','Accepted push-up shaping control and skin/clothing breast join',None),
 ('c0201e6264_top--v1','ruffled-dress-v1','Closely packed skirt layers, applied trim, asymmetric sleeves',None),
 ('c0201e0368_dwn--v1','star-velvet-v1','Butt clearance under supported skirt, alternate body settings','star-velvet-attachment-source-joins-v268'),
 ('c0201e6100_top--v1','lady-errant-v1','Open side seams and carried knot/detail over a layered coat','lady-errant-attachment-source-joins-v268'),
 ('c0201e6092_top--v1','moonfire-v1','Loose chest cloth over exposed/deformed skin',None),
 ('c0201e0824_dwn--v2','diadochos-v1','Rigid knee ornament and thigh strap attachments','diadochos-attachment-source-joins-v268'),
 ('c0201e6043_top--v1','ao-dai-v1','Continuous bodice into front/rear drapes and supported ornaments','ao-dai-attachment-source-joins-v295'),
 ('c0201e0694_top--v1','etoile-v1','Open armholes, layered rear drapes and supported necklace','etoile-attachment-source-joins-v295'),
 ('c0201e0049_dwn--v6','swimsuit-bottom-v1','Hip bands, exposed skin, waist and leg-opening joins',None),
 ('c0201e0485_top--v5','faire-joi-v1','Accepted breast/strap and rigid flower attachment control','faire-joi-attachment-source-joins-v268'),
 ('c0201e0818_top--v1','scorpion-v1','Armour shell, curved free rim and overlapping shoulder plates',None),
 ('c0201e0289_dwn--v4','cotton-smalls-v1','Shorts crotch and close thigh openings',None),
 ('c0201e0769_dwn--v2','lunar-envoy-v1','Long layered leg panels, left/right consistency and knee clearance',None),
]
cases=[]
for key,tag,reason,cache_name in rows:
    fixture=inventory/key;row=dict(key=key,tag=tag,reason=reason,fixture=str(fixture),package=str(package),output=str(OUT/'cases'/tag))
    if cache_name:
        cache=live/cache_name
        if (cache/'fresh-source-summary.json').is_file() and (cache/'body/native-bodies.json').is_file():
            row.update(checkpoint=str(cache),fixture=str(cache),stageCoverage='Verified saved upstream fit; run new static rule, published conversion and native export')
    if key=='c0201e0818_top--v1':
        cfg=json.loads((workspace/'Aetherform Refit Tool/outputs/ten-piece-generic-v1/c0201e0818_top/config.json').read_text())
        oldpath=Path(cfg['snapshot']);snapshot=json.loads(oldpath.read_text());raw=Path(snapshot['sourcePath'])
        if not raw.is_absolute():raw=oldpath.parent/raw
        capture=OUT/'captured-scorpion'
        if not (capture/'snapshot.json').is_file():
            subprocess.run(['dotnet',str(ROOT/'tools/runtime-source-check/bin/Release/net10.0-windows/Check.dll'),str(raw),str(capture)],check=True)
        row.update(fixture=str(inventory/'c0201e0038_top--v6'),snapshot=str(capture/'snapshot.json'),assets=str(capture/'materials'))
    row.setdefault('stageCoverage','Cold packaged source-to-native pipeline')
    path=OUT/(tag+'-job.json');path.write_text(json.dumps(row,indent=2));row['job']=str(path);cases.append(row)
report=dict(scope='Static-only release regression',selection='Distinct construction and failure mechanisms, not frequency of duplicated gear variants',
    cases=cases,expectedCases=len(cases),movementConversion='Published implementation; no pending breast/crotch/contour overhaul',
    installedFitsChanged=False,published=False)
(OUT/'reduced-set.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(cases=len(cases),savedStages=sum('checkpoint' in c for c in cases))))
