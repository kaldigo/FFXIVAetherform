"""Clothing-layer trial, continuing from accepted skin-clearance candidates."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_skin_clearance import repair
from zone_refit import load_graph
from garment_pipeline import export
from clean_reference import normals
from zone_shell_coherence import detect
from zone_native_shells import detect as detect_native,summary as native_summary

def run(case,output):
    base=ROOT.parent/'Aetherform Refit Tool/outputs';prep=base/'zone-constraint-refits-v5'/case/'prepared-source';old=base/'zone-drape-layer-review-v2'/case/'medium';current=base/'zone-skin-clearance-v3'/case/'zone-candidate/mesh.npz'
    if not current.exists():current=old/'zone-candidate/mesh.npz'
    out=Path(output)/case;out.mkdir(parents=True,exist_ok=False);mesh=dict(np.load(prep/'source.npz'));candidate=dict(np.load(current));p,t=mesh['position'],mesh['triangles'];q=candidate['position'];initial=np.load(old/'initial-body-field/mesh.npz')['position'];binding=dict(np.load(old/'bindings.npz'));zones=json.loads((prep/'zones.json').read_text());graph=load_graph(prep)
    frame=np.asarray(json.loads((old/'result.json').read_text())['solve']['assemblyFrame'])
    pairs,evidence=detect(mesh,graph['faceZone'],zones,partial_zone_patches=True);skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']]);fixed=binding['uvBackedVertex'].copy();fixed[np.unique(t[skin])]=True
    # The accepted fit is the rest target. Correspondence constrains subsequent
    # clearance motion; it must not snap a previously accepted shell to a new fit.
    coherent=q.copy();shell=dict(pairs=len(pairs),geometryModified=False)
    native_shells=detect_native(mesh,zones)
    after,report=repair(p,t,coherent,initial,binding,zones,graph,mesh['sourceFace'],dict(np.load(old/'cloth-layer-witnesses.npz')),pairs,True,frame,native_shells)
    if native_shells is not None:report['nativeShellEvidence']=native_summary(native_shells)
    report['shellCoherence']=dict(**shell,evidence=evidence);report['maximumMovementMm']=float(np.linalg.norm(after-q,axis=1).max(initial=0))
    export(out/'zone-candidate',{**candidate,'position':after,'normal':normals(after,t)[t]});report['beforeMesh']=str(current);(out/'clearance.json').write_text(json.dumps(report,indent=2));print(case,report['initialClothingPairs'],'->',report['remainingClothingPairs'],'skin',report['initialNovelSkinClothPairs'],'->',report['remainingNovelSkinClothPairs'],'maximum',report['maximumMovementMm'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--cases',nargs='+',required=True);a=p.parse_args()
    for case in a.cases:run(case,a.output)
