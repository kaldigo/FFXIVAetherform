"""Record only the resting Cotton Smalls contacts the user explicitly deferred.

This writes source-hash-bound test policy data, never a solver garment rule.
The region list is extracted from the previously accepted mesh, not expanded
to cover newly introduced defects.
"""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_skin_clearance import skin_pairs
BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
if __name__=='__main__':
    prep=BASE/'zone-constraint-refits-v5/cotton-smalls/prepared-source';m=np.load(prep/'source.npz');z=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];skin=np.array([z['zones'][i].get('effectiveModel',z['zones'][i]['model'])=='skin' for i in fz]);baseline=BASE/'remaining-layer-cases-v5/cotton-smalls/retained/mesh.npz';q=np.load(baseline)['position'];t=m['triangles'];native=m['sourceFace'];keys=lambda pairs:{tuple(sorted(map(int,row))) for row in native[pairs]};regions=sorted(keys(skin_pairs(q,t,skin))-keys(skin_pairs(m['position'],t,skin)))
    assert len(regions)==2,regions
    out=BASE/'remaining-acceptance-v1/deferred-regions';out.mkdir(exist_ok=True);p=out/'cotton-smalls.json';p.write_text(json.dumps(dict(sourceHash=z['sourceHash'],nativeFaceRegions=[list(v) for v in regions],reason='User explicitly deferred the minor resting overlap and crotch/movement work. Only the two resting contact regions already present in the accepted baseline are retained here.',baselineMesh=str(baseline)),indent=2));print(p,regions)
