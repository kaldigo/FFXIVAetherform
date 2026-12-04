"""Capture one real clearance system and compare exact SuperLU orderings."""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
import zone_layers
from zone_refit import load_graph
from zone_clothing_clearance import apply
BASE=ROOT.parent/'Aetherform Refit Tool/outputs';OUT=BASE/'performance-optimisation-v1'

def benchmark(Q,C,b,*args,**kwargs):
    matrix=(Q+2*(C.T@C)).tocsc();rng=np.random.default_rng(2026);rhs=rng.normal(size=matrix.shape[0]);rows=[];reference=None
    for ordering in ['COLAMD','MMD_AT_PLUS_A','MMD_ATA']:
        start=time.perf_counter();factor=splu(matrix,permc_spec=ordering);factor_seconds=time.perf_counter()-start;start=time.perf_counter()
        for _ in range(100):x=factor.solve(rhs)
        solve_seconds=(time.perf_counter()-start)/100
        if reference is None:reference=x.copy()
        row=dict(ordering=ordering,dimension=matrix.shape[0],matrixNnz=matrix.nnz,factorNnz=factor.L.nnz+factor.U.nnz,factorSeconds=factor_seconds,solveSeconds=solve_seconds,maximumDifference=float(np.abs(x-reference).max()),relativeResidual=float(np.linalg.norm(matrix@x-rhs)/np.linalg.norm(rhs)));rows.append(row);print(row,flush=True)
    (OUT/'linear-system-orderings.json').write_text(json.dumps(rows,indent=2));raise SystemExit(0)

if __name__=='__main__':
    prep=BASE/'zone-constraint-refits-v5/etoile/prepared-source';run=BASE/'remaining-acceptance-v1/orientation-safe-unified/etoile/medium';mesh=dict(np.load(prep/'source.npz'));q=np.load(run/'stage-trace.npz')['beforeCoupledClearance'];initial=np.load(run/'initial-body-field/mesh.npz')['position'];binding=dict(np.load(run/'bindings.npz'));report=json.loads((prep/'zones.json').read_text());graph=load_graph(prep);r=json.loads((run/'result.json').read_text());cloth=dict(np.load(run/'cloth-layer-witnesses.npz'));zone_layers.quadratic=benchmark;apply(mesh,q,initial,binding,report,graph,cloth,r['solve']['assemblyFrame'])
