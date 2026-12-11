"""Compare the two source witnesses on the exact rejected contact pairs."""
from pathlib import Path
import os,sys,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
package=Path(sys.argv[1]);case=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir()
sys.path[:0]=[str(package/'engine'),str(package/'engine/solver-libraries')]
from runtime_solver import bootstrap,configure
bootstrap(out/'initialization');configure(json.loads((case/'config.json').read_text()),out)
from zone_contact_geometry import native_join_mask,proper_mask
mesh=dict(np.load(case/'geometry/source.npz'));q=np.load(case/'zones/zone-candidate/mesh.npz')['position']
result=json.loads((case/'zones/result.json').read_text());pairs=np.asarray(result['crossings']['independentPenetrations'],int)
t=mesh['triangles'];raw=proper_mask(q,t,pairs)
a=native_join_mask(mesh['position'],q,t,pairs,raw);b=native_join_mask(mesh['nativeFlatPosition'],q,t,pairs,raw)
report=dict(rejectedPairs=len(pairs),reconstructedSourceBlocked=int(a.sum()),originalNativeSourceBlocked=int(b.sum()),newlyBlockedByReplacingSource=pairs[b&~a].tolist())
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
