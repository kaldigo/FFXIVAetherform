"""Inventory the frozen static engine against the isolated plugin candidate."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT.parent/'af-contact-source-engine-v267'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    changes=[]
    for folder in ['runtime/refit','tools/zone-analysis']:
        for source in sorted((SOURCE/folder).iterdir()):
            target=ROOT/folder/source.name
            if source.is_file() and source.suffix in ['.py','.json'] and (not target.is_file() or sha(source)!=sha(target)):
                changes.append(dict(path=target.relative_to(ROOT).as_posix(),newFile=not target.is_file()))
    if '--apply' in sys.argv:
        excluded={'runtime/refit/prepare_native_export.py','runtime/refit/zone_movement_roles.py'}
        applied=[]
        for row in changes:
            if row['path'] in excluded:continue
            target=ROOT/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(SOURCE/row['path'],target);applied.append(row['path'])
        runtime=ROOT/'runtime/refit/runtime_zones.py';code=runtime.read_text()
        first=code.index('    # Native writer needs exact native lineage')
        last=code.index("    (geometry/'analysis.json')",first)
        code=code[:first]+"    # Preserve the published native movement-role policy.\n    (geometry/'zone-native-policy.json').write_text(json.dumps(dict(bodyFace=face_body.tolist())))\n"+code[last:]
        needle="    mesh['normal']=corner_normals(high,mesh['position'],authored_faces)"
        assert code.count(needle)==1
        code=code.replace(needle,"""    from static_layer_clearance import apply as local_layer_clearance
    mesh,local_audit=local_layer_clearance(high,mesh,binding,zones['zones'],graph,body_atlas=config['bodyAtlas'])
    result['staticExteriorLayerCorrection']=local_audit
    (case/'static-layer-correction.json').write_text(json.dumps(local_audit,indent=2))
"""+needle)
        code=code.replace(needle,needle+"\n    if local_audit['applied']:\n        np.savez_compressed(case/'zones/zone-candidate/mesh.npz',**mesh)")
        runtime.write_text(code)
        # Keep the release's source-contact baseline identical at clearance
        # and final acceptance; the stricter history remains a separate trial.
        import runpy
        runpy.run_path(str(ROOT/'tools/static-release-validation/retain_published_contact_policy.py'))
        frozen=ROOT.parent/'tanga-movement-review-v1/combined-local-dress-20261207'
        for name in ['local_layer_relationships.py','local_sheet_clearance.py','sheet_exposure.py','triangle_ray_tree.py']:
            shutil.copyfile(frozen/name,ROOT/'runtime/refit'/name)
        contract={name:sha(ROOT/name) for name in ['runtime/refit/prepare_native_export.py','runtime/refit/runtime_body.py','solver/AnalyzedWriter.cs','solver/SurfaceSkinning.cs'] if (ROOT/name).is_file()}
        (ROOT/'tools/static-release-validation/static-scope.json').write_text(json.dumps(dict(sourceEngine=str(SOURCE),
            sourcePlugin='0f8ba0c7943c447777cdacea02f361355d167a8b',copiedStaticFiles=applied,
            excludedMovementFiles=sorted(excluded),publishedConversionHashes=contract,experimentalMovementIncluded=False),indent=2))
        print(json.dumps(dict(appliedStaticFiles=len(applied),publishedMovementRetained=True)))
    else:print(json.dumps(changes,indent=2))
