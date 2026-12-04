"""Measure fresh per-outfit density/reconstruction instead of reusing it."""
import sys,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_refit import prepare_source
BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
if __name__=='__main__':
    case='etoile';old=BASE/'zone-constraint-refits-v5'/case/'prepared-source';config=json.loads((old/'prepare-report.json').read_text());density=json.loads((old/'prepared/density-report.json').read_text());reference=next(Path(k) for k in config['inputs'] if k.endswith('.npz'));out=BASE/'performance-optimisation-v1/cold-prepare'/case;assert not out.exists();zones=json.loads((old/'zones.json').read_text());start=time.perf_counter();report=prepare_source(old.parent/'input/snapshot.json',old.parent/'input/materials',reference,zones,out,factor=1.,groups=density['densityReferenceGroups']);seconds=time.perf_counter()-start;a=dict(np.load(old/'source.npz'));b=dict(np.load(out/'source.npz'));same_topology=np.array_equal(a['triangles'],b['triangles']);delta=float(np.linalg.norm(a['position']-b['position'],axis=1).max(initial=0)) if a['position'].shape==b['position'].shape else None
    result=dict(case=case,seconds=seconds,prepareReport=report,sourceTopologyMatchesAccepted=same_topology,maximumSourcePositionDifferenceMm=delta,freshDensityAndReconstruction=True);(out/'cold-timing.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
