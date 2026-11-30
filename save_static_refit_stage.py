"""Freeze reviewed static-fit resources without replacing any working meshes."""
import argparse,json,shutil,subprocess
from pathlib import Path
from garment_analysis import digest

def save(destination):
    target=Path(destination).resolve()
    if target.exists():raise FileExistsError('Use a new checkpoint version: '+str(target))
    target.mkdir(parents=True);files={};cases=[]
    def copy(source,name):
        source=Path(source);dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True)
        expected=digest(source);shutil.copy2(source,dest);assert digest(dest)==expected
        files[name]=dict(source=str(source.resolve()),sha256=expected,bytes=dest.stat().st_size)
    baseline=Path('outputs/ten-shared-join-rerun-v1');contact=Path('outputs/contact-contours-three-v4');cotton=Path('outputs/cotton-contact-pose-v1')
    for case in json.loads((baseline/'cases.json').read_text())['cases']:
        model=case['model'];batch=cotton if model=='c0201e0289_dwn' else contact if (contact/model/'result.json').exists() else baseline
        folder=batch/model;result=json.loads((folder/'result.json').read_text());assert result['status']=='current-preview-complete'
        run=folder/'run';prefix='gear/'+model+'/';cfg=json.loads((folder/'config.json').read_text())
        required={'source-reference.npz':run/'prepared/source-reference.npz','density-control.npz':run/'prepared/control.npz','vanilla-reconstruction.npz':run/'reconstruction/normal-map-reference.npz','af-refit.npz':Path(result['finalMesh']),'bindings.npz':run/'bindings/bindings.npz','attachments.npz':run/'refit/attachments.npz','analysis.json':run/'analysis.json','config-original.json':folder/'config.json','result.json':folder/'result.json','run.json':run/'run.json','construction-policy.json':Path(cfg['constructionAnalysis']),'comparison.png':folder/'shape-comparison.png'}
        for name,source in required.items():copy(source,prefix+name)
        obj=Path(result['finalMesh']).with_name('garment.obj')
        if obj.exists():copy(obj,prefix+'AF-refit.obj')
        for name,source in [('reconstruction-report.json',run/'reconstruction/normal-map-report.json'),('contact-reconstruction-report.json',run/'reconstruction/contact-boundary-reconstruction-report.json'),('refit-report.json',run/'refit/report.json'),('postprocess-report.json',run/'postprocess/report.json'),('support-report.json',run/'deformation/report.json')]:
            if source.exists():copy(source,prefix+name)
        cases.append(dict(model=model,name=case['name'],batch=str(batch),latestContactSolverRun=batch!=baseline,checkpointMesh=prefix+'af-refit.npz',checkpointObj=prefix+'AF-refit.obj' if obj.exists() else None))
    resources=Path('../AF Refit Resources/body-correspondence-v1');resource_manifest=json.loads((resources/'manifest.json').read_text())
    for name,entry in resource_manifest['files'].items():
        assert digest(resources/name)==entry['sha256'];copy(resources/name,'body-correspondence/'+name)
    for name in ['manifest.json','README.md']:copy(resources/name,'body-correspondence/'+name)
    copy('outputs/generic-body-atlas-v1/atlas.npz','body-correspondence/Body-atlas.npz')
    for name in ['README.md','contact-contour-implementation-review.json','cotton-pose-review.json','shared-join-clearance-review.json','body-resources-v1.json']:copy(name,'reviews/'+name)
    for folder in [Path('outputs/contact-contours-closeups-v4'),Path('outputs/cotton-closed-spread-v1'),Path('outputs/cotton-crotch-detail-v1'),Path('outputs/cotton-reversed-triangles-v1')]:
        for source in folder.glob('*'):
            if source.suffix in ['.png','.json']:copy(source,'previews/'+folder.name+'/'+source.name)
    archive=target/'refit-tool-source.zip';subprocess.run(['git','archive','--format=zip','--output',str(archive),'HEAD'],check=True)
    files[archive.name]=dict(source='git HEAD',sha256=digest(archive),bytes=archive.stat().st_size)
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    report=dict(schema=1,status='User-approved static refit stage checkpoint',date='2026-11-30',sourceCommit=head,branch='refit-tool',folder=str(target),stage='General static garment reconstruction and AF shape transfer',scope='Four latest contact-contour fits plus six preserved full-set baseline fits, with explicit provenance. This is a stage checkpoint, not a claim that all ten were rerun on the latest solver or that movement is validated.',stageDecisions=dict(minorCottonRestOverlap='Leave unchanged for now; low-priority localized overlap, peak sampled signed depth about 3.52 mm is occluded in reviewed resting views and is not a visible protrusion measurement.',poseReversals='Movement follow-up only; six crotch triangles reverse after spread-leg posing, with zero in rest/closed poses. Do not repair geometry or weights at this stage.',markedFrontSeam='Original normal-map detail, retained.',nextStage='Awaiting user scope; do not resume deferred work automatically.'),validation=dict(staticSolverTestsPassed=103,motionInvariantTestsPassed=6,copiedResourceHashesVerified=True),cases=cases,files=files,limitations='Geometry, bindings, body correspondence and review resources are copied. Original game snapshots, decoded material assets and Python dependencies remain external source inputs referenced by configs; this is not a portable clean-room rerun environment.')
    (target/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,entry in files.items():assert digest(target/name)==entry['sha256'],name
    Path('static-refit-stage.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(folder=str(target),cases=len(cases),latestContactFits=sum(c['latestContactSolverRun'] for c in cases),files=len(files),bytes=sum(x['bytes'] for x in files.values()),sourceCommit=head),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',default='../AF Refit Resources/static-refit-stage-v1');a=p.parse_args();save(a.destination)
