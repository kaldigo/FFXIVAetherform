"""Test the local correction on a declined candidate; never emit a fit."""
from pathlib import Path
import sys,json,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
package=Path(sys.argv[1]);case=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir()
sys.path[:0]=[str(package/'engine'),str(package/'engine/solver-libraries')]
from runtime_solver import bootstrap,configure
bootstrap(out/'initialization');cfg=json.loads((case/'config.json').read_text());configure(cfg,out)
from zone_refit import load_graph
from static_layer_clearance import apply
mesh=dict(np.load(case/'geometry/source.npz'));candidate=dict(np.load(case/'zones/zone-candidate/mesh.npz'))
binding=dict(np.load(case/'zones/bindings.npz'));zones=json.loads((case/'geometry/zones.json').read_text());graph=load_graph(case/'geometry')
result,audit=apply(mesh,candidate,binding,zones['zones'],graph,cfg['bodyAtlas'])
np.savez_compressed(out/'candidate.npz',position=result['position'])
old=json.loads((case/'zones/result.json').read_text())
(out/'report.json').write_text(json.dumps(dict(originalDeclineReasons=old['declineReasons'],local=audit,originalIndependentPairs=old.get('crossings',{}).get('independentPenetrations'),geometryAcceptanceNotOverridden=True),indent=2));print(json.dumps(audit))
