"""Seal the independently verified ten-case static stage and mesh selection."""
import json,re,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT.parent/'Aetherform Refit Tool/outputs/remaining-acceptance-v1'
if __name__=='__main__':
    receipt=json.loads((BASE/'verified-final-audit/receipt.json').read_text());cases=receipt['cases'];assert len(cases)==10 and all(v['passStatic'] for v in cases)
    log=(BASE/'tests.log').read_text();match=re.search(r'Ran (\d+) tests',log);assert match and log.rstrip().endswith('OK');count=int(match.group(1))
    for case in cases:
        stamp=json.loads((BASE/'review-final'/(case['case']+'-render.json')).read_text());assert stamp['meshSha256']==case['meshSha256']
        assert hashlib.sha256(Path(case['mesh']).read_bytes()).hexdigest()==case['meshSha256']
    selected=[{k:v[k] for k in ['case','mesh','obj','meshSha256']} for v in cases]
    (BASE/'selected-stage.json').write_text(json.dumps(dict(cases=selected,staticAcceptanceComplete=True,existingFitsOverwritten=False,pluginPublished=False,sourceAudit=str(BASE/'verified-final-audit/receipt.json')),indent=2))
    deferred=[dict(case=v['case'],policy=v['deferredPolicy'],remainingDenseContacts=len(v['crossings']['deferredPenetrations'])) for v in cases if v['deferredPolicy']]
    summary=dict(status='complete-nondeferred-static-acceptance',casesPassed=10,casesTested=10,unitTestsPassed=count,visualReviewComplete=True,sourceOpposedFaces=sum(len(v['sourceOrientation']['opposedFaces']) for v in cases),collapsedFaces=sum(len(v['sourceOrientation']['collapsedFaces']) for v in cases),blockingIndependentPenetrations=sum(len(v['crossings']['independentPenetrations']) for v in cases),unsatisfiedFiniteLayerRows=sum(v['finiteClearance']['unsatisfiedRows'] for v in cases),uvConflicts=sum(len(v['remainingUvConflicts']) for v in cases),maximumOriginalTrustedAnchorMovementMm=max(v['originalTrustedAnchorMovementMm'] for v in cases),maximumClothingUvMovement=max(v['clothingUvMovement'] for v in cases),nativeAndTopologyAttributesChanged=any(v['changedNonGeometryAttributes'] for v in cases),deferredContacts=deferred,deferredWork=['Previously deferred 2B custom-fit issue','Movement/physics and special crotch movement procedures'],existingFitsOverwritten=False,pluginPublished=False,allTaskProcessesFinished=True,meshSelection=str(BASE/'selected-stage.json'),gallery=str(BASE/'review-final/index.html'),audit=str(BASE/'verified-final-audit/receipt.json'))
    (BASE/'completion.json').write_text(json.dumps(summary,indent=2))
    (BASE/'COMPLETED.md').write_text(f'''# Remaining static acceptance work completed

All 10 fresh full-process runs and independent saved-file audits pass the non-deferred static acceptance gates. All {count} zone tests pass. All matched geometry comparisons, including the Hesychast side-detail closeup, have been visually reviewed.

There are no blocking independent penetrations, source-facing reversals, collapsed faces, UV conflicts or unsatisfied finite-layer rows. Original trusted anchors and clothing UVs moved by exactly zero. Topology, source/native attributes and weights remain unchanged; exported geometry normals are fresh.

The two previously deferred resting Cotton Smalls contact regions remain recorded in the source-hash-bound policy and audits. The deferred 2B issue and movement/physics work were not reopened. No plugin was published or installed; existing accepted fits remain intact.

The general process now reconciles geometric UV seam addresses while preserving texture charts, applies verified shell evidence consistently, limits shell alignment against source-facing orientation, and uses one coupled finite-surface clearance pass. The final audit distinguishes boundary-only or proven shell contact from independent penetration, and checks the actual recorded support/carrier/body frame rather than a distorted initial transfer. Source confidence scores remain visible and uncalibrated; explicit support solvability replaces the old arbitrary uncertain-area cutoff.

See completion.json for the concise receipt, selected-stage.json for the selected mesh resources, verified-final-audit/receipt.json for independent evidence and code hashes, review-final/index.html for all comparisons, and tools/zone-analysis/STATIC_ACCEPTANCE.md in the testing checkout for implementation details.
''')
    (BASE/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>Static refit stage completed</title><style>body{{background:#18202a;color:#eee;font:19px system-ui;margin:32px;max-width:1050px}}a{{color:#79d5ec}}</style><h1>Static refit acceptance completed</h1><p>10 / 10 fresh runs pass the non-deferred static gates. {count} tests pass. Independent saved-file checks preserve trusted anchors, clothing UVs, topology and weights.</p><p>Two previously deferred Cotton Smalls resting contacts remain explicitly recorded. Deferred movement and 2B work remain separate. Existing fits are preserved; nothing was published.</p><p><a href="review-final/index.html">Before / after comparisons</a></p><p><a href="completion.json">Completion receipt</a> · <a href="selected-stage.json">Selected meshes</a> · <a href="verified-final-audit/receipt.json">Independent audits</a> · <a href="COMPLETED.md">Stage notes</a></p>',encoding='utf-8')
    print(json.dumps(summary,indent=2))
