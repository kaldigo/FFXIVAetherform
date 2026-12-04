"""Apply the current general final-layer operator to fresh, preserved runs."""
import sys,json,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_refit import load_graph
from zone_clothing_clearance import apply
from garment_pipeline import export
from clean_reference import normals
BASE=ROOT.parent/'Aetherform Refit Tool/outputs'

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cases',nargs='+',required=True);a.add_argument('--runs',required=True);a.add_argument('--output',required=True);v=a.parse_args()
    for case in v.cases:
        prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';old=Path(v.runs)/case/'medium';out=Path(v.output)/case/'medium';out.mkdir(parents=True,exist_ok=False);mesh=dict(np.load(prep/'source.npz'));before=dict(np.load(old/'zone-candidate/mesh.npz'));initial=np.load(old/'initial-body-field/mesh.npz')['position'];binding=dict(np.load(old/'bindings.npz'));report=json.loads((prep/'zones.json').read_text());graph=load_graph(prep);r=json.loads((old/'result.json').read_text());cloth=dict(np.load(old/'cloth-layer-witnesses.npz'))
        q,audit=apply(mesh,before['position'],initial,binding,report,graph,cloth,r['solve']['assemblyFrame']);r['finalRepair']=audit
        for name,pos in [('initial-body-field',initial),('zone-candidate',q)]:export(out/name,{**before,'position':pos,'normal':normals(pos,mesh['triangles'])[mesh['triangles']]})
        np.savez_compressed(out/'bindings.npz',**binding);np.savez_compressed(out/'cloth-layer-witnesses.npz',**cloth);r['previousRun']=str(old.resolve());(out/'result.json').write_text(json.dumps(r,indent=2));print(case,audit['adopted'],audit['rejectionReasons'],audit['maximumMovementMm'],flush=True)
