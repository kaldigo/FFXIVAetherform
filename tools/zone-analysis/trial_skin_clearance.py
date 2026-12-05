"""Isolated clearance experiment on saved candidates. No existing fits overwritten."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_skin_clearance import repair
from zone_refit import load_graph
from garment_pipeline import export
from clean_reference import normals

def run(case,output):
    base=ROOT.parent/'Aetherform Refit Tool/outputs';prepared=base/'zone-constraint-refits-v5'/case/'prepared-source';old=base/'zone-drape-layer-review-v2'/case/'medium';out=Path(output)/case;out.mkdir(parents=True,exist_ok=False)
    mesh=dict(np.load(prepared/'source.npz'));candidate=dict(np.load(old/'zone-candidate/mesh.npz'));p,t=mesh['position'],mesh['triangles'];q=candidate['position'];initial=np.load(old/'initial-body-field/mesh.npz')['position'];binding=dict(np.load(old/'bindings.npz'));zones=json.loads((prepared/'zones.json').read_text());graph=load_graph(prepared)
    after,report=repair(p,t,q,initial,binding,zones,graph,mesh['sourceFace'],dict(np.load(old/'cloth-layer-witnesses.npz')),np.load(old/'source-shell-coherence.npz')['pairs'])
    export(out/'zone-candidate',{**candidate,'position':after,'normal':normals(after,t)[t]});(out/'clearance.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(case=case,**report)),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--cases',nargs='+',required=True);args=a.parse_args()
    for case in args.cases:run(case,args.output)
