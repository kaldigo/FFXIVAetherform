"""Run source-only zone validation; fixture names never enter the analyser."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit')]
from analyze_garment_zones import run


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',type=Path,default=root/'tools/zone-review-cases.json');a=p.parse_args()
    if a.output.exists():raise ValueError('Use a new validation output folder')
    a.output.mkdir(parents=True);summaries=[]
    for case in json.loads(a.cases.read_text())['cases']:
        snapshot=a.bundle_root/'data/analysis'/case['model']/'snapshot.json';report=run(snapshot,root/'solver/NativeMorph.map.gz',a.output/case['id'],a.bundle_root)
        arrays=np.load(a.output/case['id']/'zones.npz');areas=arrays['area'];active=areas>1e-10
        if np.any(arrays['zone'][active]<0):raise AssertionError('Unassigned active source face')
        if not np.isfinite(arrays['transitionSupportWeight']).all():raise AssertionError('Nonfinite transition')
        for zone in report['zones']:
            for probe in zone['probes'].values():
                if probe['supportMissing'] or probe['rootErrorMm']>1e-6:raise AssertionError('Selected model violates its support roots')
        total=float(areas.sum());large=[z for z in report['zones'] if z['areaMm2']>=total*.01]
        summary=dict(**case,zones=len(report['zones']),zonesAtLeastOnePercentOfSourceArea=len(large),largeZones=[dict(id=z['id'],model=z['model'],areaPercent=100*z['areaMm2']/total,uncertain=z['uncertain']) for z in large],seconds=report['seconds'],symmetry=report['symmetry']['effectiveAudit'],resolvedCarriers=report['resolvedCarrierAudit']['resolved'],carrierProbeCoverage='carrier deformation is not integrated; source relationship validated',attachmentFeatures=dict(Counter(f['kind'] for f in report['attachmentFeatures'])),carrierCandidates=report['carrierAudit']['candidateRelationships'],transitions=len(report['transitions']),transitionOverlapFaces=sum(len(t['overlapFaces']) for t in report['transitions']),recoveredSeamEdges=report['surfaceRecovery']['recoveredSeamEdges'],unassignedActiveFaces=0,
                     probeReversedFaces=sum(p['reversedFaces'] for z in report['zones'] for p in z['probes'].values()),maximumProbeRootErrorMm=max((p['rootErrorMm'] for z in report['zones'] for p in z['probes'].values()),default=0),sourceHash=report['sourceHash'])
        summaries.append(summary);print(json.dumps(summary),flush=True)
    (a.output/'validation.json').write_text(json.dumps(dict(schema=1,sourceCommit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),cases=summaries,fitGenerated=False,manualLabelsUsed=False,sourceMeshesChanged=False),indent=2)+'\n')
    cards=''.join(f'<section><h2>{c["name"]}</h2><a href="{c["id"]}/analysis.json">Analysis</a> | <a href="{c["id"]}/attachments.json">Attachment data</a><img src="{c["id"]}/zones.png"><img src="{c["id"]}/supports.png"></section>' for c in summaries)
    (a.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Source zone analysis prototype</title><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{max-width:100%;display:block}a{color:#8bd7ff}section{margin-bottom:50px}</style><h1>Source zone analysis prototype</h1><p>Analysis only. Existing source geometry and refits remain unchanged.</p>'+cards)


if __name__=='__main__':main()
