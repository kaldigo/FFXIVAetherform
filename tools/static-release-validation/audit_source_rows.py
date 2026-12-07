"""Check whether the accepted reconstructed source satisfies its own layer rows."""
from pathlib import Path
import sys,json,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
package=Path(sys.argv[1]);case=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir()
sys.path[:0]=[str(package/'engine'),str(package/'engine/solver-libraries')]
from runtime_solver import bootstrap,configure
bootstrap(out/'initialization')
cfg=json.loads((case/'config.json').read_text());configure(cfg,out)
import native_contact_history,native_alias_contact
native_contact_history.install(case/'geometry',out/'native-history')
native_alias_contact.install(case/'geometry/source.npz',out/'alias')
import zone_layers
mesh=dict(np.load(case/'geometry/source.npz'));graph=dict(np.load(case/'geometry/constraint-graph.npz'));zones=json.loads((case/'geometry/zones.json').read_text())
skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
cloth=dict(np.load(case/'zones/cloth-layer-witnesses.npz'))
p,t=mesh['position'],mesh['triangles']
context=zone_layers.build_layer_context(p,t,graph['faceZone'],zones,skin,native=mesh['sourceFace'])
C,b,kinds,addresses=zone_layers.layer_rows(p,t,p,graph['faceZone'],zones,skin,cloth=cloth,finite_hosts=True,include_addresses=True,context=context)
deficit=b-C@p.ravel();ids=np.flatnonzero(deficit>1e-3)
result=dict(rows=len(b),unsatisfiedSourceRows=len(ids),maximumSourceDeficitMm=float(deficit.max(initial=0)),violations=[dict(row=int(i),kind=kinds[i],faces=addresses[i].tolist(),deficitMm=float(deficit[i])) for i in ids])
(out/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
