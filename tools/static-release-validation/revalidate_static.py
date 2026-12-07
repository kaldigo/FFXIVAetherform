"""Re-run final geometry gates on saved stages under the candidate policy."""
import json
from pathlib import Path
import numpy as np

def check(case,config,result,cache):
    from zone_refit import load_graph
    import zone_layers,zone_final_acceptance
    from zone_shell_contacts import classifier
    from zone_native_shells import detect
    from native_variant_contacts import install as variants
    from native_contact_history import install as history
    from native_alias_contact import install as aliases
    from native_corner_provenance import install as corner_provenance
    from physical_contact_resolution import install as resolution
    audit=case/'revalidation';audit.mkdir()
    mesh=dict(np.load(case/'geometry/source.npz'));finished=dict(np.load(case/'zones/zone-candidate/mesh.npz'))
    binding=dict(np.load(case/'zones/bindings.npz'));graph=load_graph(case/'geometry');zones=json.loads((case/'geometry/zones.json').read_text())
    variants(case/'geometry',config['snapshot'],config.get('nativeVisibilityStates',[]),audit/'visibility')
    history(case/'geometry',audit/'history');aliases(case/'geometry/source.npz',audit/'aliases')
    _,restore_corner=corner_provenance(mesh);restore_resolution=resolution(mesh,audit/'resolution')
    try:
        skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
        context=zone_layers.build_layer_context(mesh['position'],mesh['triangles'],graph['faceZone'],zones,skin,native=mesh['sourceFace'])
        cloth=dict(np.load(cache/'zones/cloth-layer-witnesses.npz'));initial=np.load(cache/'zones/initial-body-field/mesh.npz')['position']
        pairs=np.load(cache/'zones/source-shell-coherence.npz')['pairs'];shell=classifier(mesh,graph['faceZone'],pairs,detect(mesh,zones))
        q=finished['position']
        finite=zone_final_acceptance.finite_clearance(mesh,q,initial,binding,zones,graph,cloth,context=context)
        contacts=zone_final_acceptance.contacts(mesh,q,shell,context=context)
        orient=zone_final_acceptance.source_orientation(mesh,q,binding,zones,graph,np.asarray(result['solve']['assemblyFrame']),result['solve']['zones'])
        passed=not finite['unsatisfiedRows'] and not contacts['independentPenetrations'] and not orient['opposedFaces'] and not orient['collapsedFaces']
        report=dict(passed=passed,finite=finite,contacts=contacts,orientation=orient,reusedCandidateGeneration=True,fullColdRunClaimed=False)
        (audit/'report.json').write_text(json.dumps(report,indent=2));assert passed,'Saved-stage geometry revalidation failed'
        return dict(passed=True,unsatisfiedFiniteRows=0,independentPenetrations=0,reversedFaces=0)
    finally:restore_resolution();restore_corner()
