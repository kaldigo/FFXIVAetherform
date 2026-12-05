"""Continue the retained layer stage, preserving all prior candidates."""
import sys,json,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_refit import load_graph
from zone_skin_clearance import repair
from zone_native_shells import detect as native_detect,summary
from zone_shell_coherence import detect
from zone_clothing_clearance import assess
from zone_orientation import audit as orientation_audit
from garment_pipeline import export
from clean_reference import normals

BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
def run(case,output,elastic=False):
    prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';old=BASE/'zone-drape-layer-review-v2'/case/'medium';stage=json.loads((BASE/'zone-clothing-clearance-v1/retained-stage.json').read_text());record=next(v for v in stage['cases'] if v['case']==case);before=Path(record['mesh']);target=Path(output)/case;target.mkdir(parents=True,exist_ok=False)
    mesh=dict(np.load(prep/'source.npz'));previous=dict(np.load(before));p,t=mesh['position'],mesh['triangles'];q=previous['position'];binding=dict(np.load(old/'bindings.npz'));report=json.loads((prep/'zones.json').read_text());graph=load_graph(prep);initial=np.load(old/'initial-body-field/mesh.npz')['position'];cloth=dict(np.load(old/'cloth-layer-witnesses.npz'));frame=json.loads((old/'result.json').read_text())['solve']['assemblyFrame'];pairs,evidence=detect(mesh,graph['faceZone'],report,partial_zone_patches=True);native=native_detect(mesh,report)
    candidate,audit=repair(p,t,q,initial,binding,report,graph,mesh['sourceFace'],cloth,pairs,True,frame,native,rigid_shells=not elastic);audit=assess(q,candidate,t,audit,orientation_audit(mesh,q,candidate,binding,report,graph));audit.update(case=case,beforeMesh=str(before),nativeShellEvidence=summary(native),sourceShellEvidence=evidence,elasticShells=elastic)
    for name,positions in [('trial',candidate),('retained',candidate if audit['adopted'] else q)]:export(target/name,{**previous,'position':positions,'normal':normals(positions,t)[t]})
    (target/'result.json').write_text(json.dumps(audit,indent=2));print(case,audit['initialClothingPairs'],'->',audit['remainingClothingPairs'],'adopted',audit['adopted'],'remaining raw shell',audit['remainingPairedShellContacts'],'max',audit['maximumMovementMm'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cases',nargs='+',required=True);a.add_argument('--output',required=True);a.add_argument('--elastic',action='store_true');args=a.parse_args()
    for case in args.cases:run(case,args.output,args.elastic)
