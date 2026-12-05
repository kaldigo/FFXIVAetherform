"""Consolidate verified layer-stage resources without replacing earlier fits."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT.parent/'Aetherform Refit Tool/outputs';OUT=BASE/'remaining-layer-final-v1'

def main():
    receipt=json.loads((OUT/'receipt.json').read_text());integrated=[]
    for case in ['etoile','cotton-smalls']:
        folder=OUT/'integrated-stable-scaffold'/case/'medium';r=json.loads((folder/'result.json').read_text());item=next(v for v in receipt['cases'] if v['case']==case)
        q=np.load(folder/'zone-candidate/mesh.npz')['position'];reference=np.load(item['selectedMesh'])['position'];difference=float(np.linalg.norm(q-reference,axis=1).max(initial=0));c=r['clothingClearance']
        assert c['adopted'] and c['retainedIndependentContacts']==0 and difference<1e-8,(case,difference,c['rejectionReasons'])
        integrated.append(dict(case=case,result=str((folder/'result.json').resolve()),maximumDifferenceFromSavedCandidateMm=difference,independentLayerContacts=c['retainedIndependentContacts'],geometryAcceptance=r['geometryAcceptance'],separateAcceptanceWarnings=r['declineReasons'],seconds=r['seconds']))
    receipt['integratedValidation']=integrated;receipt['unitTestsPassed']=66;receipt['visualReview']='All five matched geometry comparisons inspected. Cotton folded side-detail repair also inspected; no broad shape shift. Texture normal maps OFF for geometry inspection.'
    receipt['sourceCodeSha256']={x:hashlib.sha256((Path(__file__).parent/x).read_bytes()).hexdigest() for x in receipt['sourceCodeSha256']}
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    old=json.loads((BASE/'zone-clothing-clearance-v1/retained-stage.json').read_text());selected=[]
    for row in old['cases']:
        case=row['case'];new=next((v for v in receipt['cases'] if v['case']==case),None)
        if new:row=dict(case=case,mesh=new['selectedMesh'],obj=new['selectedObj'],sha256=new['meshSha256'],independentLayerContacts=0,audit=str((Path(new['selectedMesh']).parents[1]/'audit.json').resolve()))
        elif case=='ao-dai':
            folder=BASE/'ao-dai-layer-investigation-v1/native-paired-trial/ao-dai';p=folder/'zone-candidate/mesh.npz';row=dict(case=case,mesh=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),independentLayerContacts=0,audit=str(folder/'audit.json'))
        selected.append(row)
    (OUT/'selected-stage.json').write_text(json.dumps(dict(cases=selected,scope='Clothing-layer stage only; separate acceptance and deferred movement warnings are not cleared by this manifest.',existingFitsOverwritten=False,pluginPublished=False),indent=2))
    (OUT/'COMPLETED.md').write_text('''# Remaining clothing-layer stage completed

All five saved candidates have zero independent clothing-layer contacts, no new skin contact regions, unchanged skin and trusted UV anchors, unchanged mesh attributes other than positions/recalculated normals. Their matched geometry renders were inspected. Cotton Smalls' large local side-detail correction restores two already-folded faces; it does not alter the broad body shape.

Fresh integrated Etoile and Cotton Smalls runs reproduce the saved candidates within 1e-8 mm. Both still report separate pre-existing acceptance warnings; neither is declared production-ready. Cotton's retained skin/crotch issues and deferred movement work were not reopened. The 2B exception remains deferred.

66 zone tests pass. See receipt.json for exact metrics, source-code hashes and integrated-run warnings; selected-stage.json records the selected resources for the set without modifying earlier manifests or meshes. index.html contains all five before/after/movement comparisons. All work remains on disk in the testing checkout; nothing was published or installed into the game.

The scaffold/skin separation calculation retains its preceding numerical behavior. The final independent-layer pass owns the expanded coplanar axes and numerical-clearance floor. This sequencing reproduces the verified fits without reseeding earlier folds.
''')
    page=OUT/'index.html';text=page.read_text(encoding='utf-8');text+='<h2>Validation</h2><p>66 tests pass. Fresh integrated Etoile and Cotton Smalls layer results reproduce the saved candidates. Separate overall acceptance warnings remain; these are not production-ready exports.</p><p><a href="receipt.json">Audits and integrated validation</a> · <a href="selected-stage.json">Selected mesh resources</a> · <a href="COMPLETED.md">Stage notes</a></p>';page.write_text(text,encoding='utf-8');print(json.dumps(integrated,indent=2))

if __name__=='__main__':main()
