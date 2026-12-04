"""Independent saved-file audit and receipt for the complete static test set."""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_refit import load_graph
from zone_final_acceptance import source_orientation,finite_clearance,contacts,analysis_readiness
from zone_native_shells import detect as native_detect
from zone_shell_coherence import detect
from zone_shell_contacts import classifier
from clean_reference import normals
BASE=ROOT.parent/'Aetherform Refit Tool/outputs'

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--runs',required=True);a.add_argument('--output',required=True);a.add_argument('--cases',nargs='+');v=a.parse_args();out=Path(v.output);out.mkdir(parents=True,exist_ok=True);old=json.loads((BASE/'remaining-layer-final-v1/selected-stage.json').read_text());rows=[]
    for before in old['cases']:
        case=before['case']
        if v.cases and case not in v.cases:continue
        run=Path(v.runs)/case/'medium';r=json.loads((run/'result.json').read_text());prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';source=dict(np.load(prep/'source.npz'));mesh=dict(np.load(run/'zone-candidate/mesh.npz'));previous=dict(np.load(before['mesh']));binding=dict(np.load(run/'bindings.npz'));old_binding=np.load(BASE/'zone-drape-layer-review-v2'/case/'medium/bindings.npz');initial=np.load(run/'initial-body-field/mesh.npz')['position'];report=json.loads((prep/'zones.json').read_text());graph=load_graph(prep);q,t=mesh['position'],mesh['triangles'];cloth=dict(np.load(run/'cloth-layer-witnesses.npz'));pairs,_=detect(source,graph['faceZone'],report,partial_zone_patches=True);shell_contact=classifier(source,graph['faceZone'],pairs,native_detect(source,report));keep=np.array([not shell_contact(int(x),int(y)) for x,y in np.c_[cloth['childFace'],cloth['hostFace']]],bool);cloth={k:x[keep] for k,x in cloth.items()};policy=BASE/'remaining-acceptance-v1/deferred-regions'/(case+'.json');deferred=()
        if policy.exists():
            policy_data=json.loads(policy.read_text());assert policy_data['sourceHash']==report['sourceHash'];deferred=policy_data['nativeFaceRegions']
        orientation=source_orientation(source,q,binding,report,graph,r['solve']['assemblyFrame'],r['solve']['zones']);clearance=finite_clearance(source,q,initial,binding,report,graph,cloth,deferred);crossings=contacts(source,q,shell_contact,deferred);readiness=analysis_readiness(report,graph,r['solve']);attributes=[k for k in previous if k not in ('position','normal','uv')];changed=[k for k in attributes if k not in mesh or not np.array_equal(mesh[k],previous[k])];skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']]);trusted=old_binding['uvBackedVertex'];trusted_error=float(np.linalg.norm(q[trusted]-previous['position'][trusted],axis=1).max(initial=0));uv_error=float(np.abs(mesh['uv'][~skin]-previous['uv'][~skin]).max(initial=0));fresh=bool(np.allclose(mesh['normal'],normals(q,t)[t],atol=1e-9));movement=np.linalg.norm(q-previous['position'],axis=1)
        failures=[]
        if orientation['opposedFaces'] or orientation['collapsedFaces']:failures.append('source-orientation')
        if clearance['unsatisfiedRows']:failures.append('finite-clearance')
        if crossings['independentPenetrations']:failures.append('independent-penetration')
        if not readiness['ready']:failures.append('support-solvability')
        if r['bodyBinding']['uvConflictVertices']:failures.append('uv-conflict')
        if changed or uv_error or trusted_error>1e-6 or not fresh:failures.append('preservation')
        row=dict(case=case,passStatic=not failures,failures=failures,sourceOrientation=orientation,finiteClearance=clearance,crossings=crossings,analysisReadiness=readiness,changedNonGeometryAttributes=changed,originalTrustedAnchorMovementMm=trusted_error,clothingUvMovement=uv_error,freshNormals=fresh,maximumMovementFromPreviousStageMm=float(movement.max(initial=0)),rmsMovementFromPreviousStageMm=float(np.sqrt(np.mean(movement**2))),previousMesh=before['mesh'],mesh=str((run/'zone-candidate/mesh.npz').resolve()),obj=str((run/'zone-candidate/garment.obj').resolve()),meshSha256=hashlib.sha256((run/'zone-candidate/mesh.npz').read_bytes()).hexdigest(),runSeconds=r['seconds'],deferredPolicy=str(policy) if deferred else None,remainingUvConflicts=r['bodyBinding']['uvConflictVertices'],reconciledUvSeams=len(r['bodyBinding'].get('reconciledSeams',[])))
        (out/(case+'.json')).write_text(json.dumps(row,indent=2));rows.append(row);print(case,row['passStatic'],failures,'opposed',len(orientation['opposedFaces']),'finite',clearance['unsatisfiedRows'],'penetrations',len(crossings['independentPenetrations']),'trusted mm',trusted_error,flush=True)
    (out/'receipt.json').write_text(json.dumps(dict(cases=rows,codeSha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('zone_*.py')},existingFitsOverwritten=False,pluginPublished=False,scope='Static base-geometry acceptance only; user-deferred contacts are explicit source-hash-bound policy data, not garment rules.'),indent=2))
