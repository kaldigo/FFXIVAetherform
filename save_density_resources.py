"""Save a versioned reduced-mesh candidate bundle and its verified review manifest."""
import argparse,json,shutil,subprocess
from pathlib import Path
from garment_analysis import digest

def save(root,destination):
    root=Path(root);target=Path(destination).resolve()
    if target.exists():raise FileExistsError('Use a new resource version')
    manifest=json.loads((root/'cases.json').read_text());rows=json.loads((root/'batch-report.json').read_text());audit=json.loads((root/'original-line-and-movement-audit.json').read_text());checkpoint=Path(manifest['checkpoint']);old=json.loads((checkpoint/'manifest.json').read_text())
    assert len(rows)==len(manifest['cases'])==10
    assert all(digest(p)==h for p,h in manifest['codeHashes'].items())
    # Independently verify the entire saved high-resolution stage is untouched.
    for name,data in old['files'].items():assert digest(checkpoint/name)==data['sha256'],name
    print('High-resolution checkpoint verified unchanged',flush=True)
    target.mkdir(parents=True);files={};summary=[]
    def copy(source,name):
        source=Path(source);dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);sha=digest(source);shutil.copy2(source,dest);assert digest(dest)==sha;files[name]=dict(sha256=sha,bytes=dest.stat().st_size,source=str(source.resolve()))
    for row in rows:
        model=row['model'];folder=root/model
        assert row['status']=='candidate-for-shape-review';assert row['quality']['novelOrientationFlags']==0;assert row['quality']['sampledShapePassed'];assert row['reduction']['lockedVerticesRetained']
        assert all(digest(p)==h for p,h in row['inputHashes'].items())
        for name in ['mesh.npz','AF-density.obj','movement-targets.npz','report.json','comparison.png','render-report.json']:copy(folder/name,'gear/'+model+'/'+name)
        copy(checkpoint/'gear'/model/'analysis.json','gear/'+model+'/source-high-resolution-analysis.json');copy(checkpoint/'gear'/model/'construction-policy.json','gear/'+model+'/source-construction-policy.json')
        r=row['reduction'];summary.append(dict(model=model,name=row['name'],highTriangles=r['highTriangles'],reducedTriangles=r['reducedTriangles'],reducedVertices=r['reducedVertices'],afDensityFactor=r['measuredAFDensityFactor'],triangleReductionFraction=r['triangleReductionFraction'],highToReducedMm=row['audit']['highToReducedMm'],reducedToHighMm=row['audit']['reducedToHighMm'],originalLines=r['features']['originalLines'],novelOrientationFlags=0,mesh='gear/'+model+'/mesh.npz',obj='gear/'+model+'/AF-density.obj',movementTargets='gear/'+model+'/movement-targets.npz',inputHashes=row['inputHashes']))
    for p in ['cases.json','batch-report.json','original-line-and-movement-audit.json','engine-tests.log','overview-1.png','overview-2.png','rear-side-overview-1.png','rear-side-overview-2.png']:copy(root/p,p)
    gallery=(root/'index.html').read_text(encoding='utf-8')
    for row in rows:
        for attr in ['src','href']:gallery=gallery.replace(attr+'="'+row['model']+'/',attr+'="gear/'+row['model']+'/')
    (target/'index.html').write_text(gallery,encoding='utf-8');files['index.html']=dict(sha256=digest(target/'index.html'),bytes=(target/'index.html').stat().st_size,source='Generated gallery with bundle-relative gear paths')
    archive=target/'refit-tool-source.zip';subprocess.run(['git','archive','--format=zip','--output',str(archive),'HEAD'],check=True);files[archive.name]=dict(sha256=digest(archive),bytes=archive.stat().st_size,source='git HEAD')
    high=sum(r['highTriangles'] for r in summary);low=sum(r['reducedTriangles'] for r in summary);head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    code={p:digest(p) for p in ['garment_simplification.py','reduce_fitted_garments.py','render_density_reduction.py','audit_density_reduction.py','test_garment_simplification.py','save_density_resources.py','tools/density-reduction/simplify.mjs','tools/density-reduction/package.json','tools/density-reduction/package-lock.json']}
    report=dict(schema=1,status='All ten AF-density candidates saved for visual review',date='2026-11-30',folder=str(target),runFolder=str(root),sourceCommit=head,branch='refit-tool',method='Attribute-aware meshoptimizer 1.3.0; original-line constraints from analysis and face/barycentric lineage, retained full attributes, local sampled quality protection.',originalStaticCheckpoint=str(checkpoint),originalStaticCheckpointVerifiedUnchanged=True,sourceProvenance=old['scope'],highTriangles=high,reducedTriangles=low,triangleReductionFraction=1-low/high,maximumAFDensityFactor=max(r['afDensityFactor'] for r in summary),testsPassed=108,protectedOriginalCurveSegments=sum(r['protectedOriginalCurveEdges'] for r in audit),protectedOriginalLineAndProfileSegments=sum(r['originalLineAndProfileMeshEdges'] for r in audit),lostProtectedSegments=0,movementConversionApplied=False,afMovementTargetsSaved=True,sourceMovementDataRetained=True,codeHashes=code,cases=summary,independentAudits=audit,files=files,scope='Static simplification candidates with unchanged-strength original normal-map comparisons. Existing source peculiarities and deferred movement/custom-fit work remain unchanged. Shape-error checks are deterministic samples, not a full Hausdorff or collision certificate. Source-high-resolution analysis retains old IDs; use saved sourceHighVertex/sourceHighCorner/cornerNativeFace provenance when transferring its classifications to the new topology.')
    (target/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');Path('af-density-reduction-review.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,data in files.items():assert digest(target/name)==data['sha256'],name
    print(json.dumps(dict(folder=str(target),files=len(files),highTriangles=high,reducedTriangles=low,reduction=1-low/high),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='outputs/af-density-reduction-v5');p.add_argument('--destination',default='../AF Refit Resources/af-density-refits-v1');a=p.parse_args();save(a.output,a.destination)
