"""Create separate AF-density candidates from the saved static refit checkpoint."""
import argparse,json,shutil,time,traceback
from pathlib import Path
import numpy as np
from garment_simplification import simplify,movement_targets,geometry_audit,refinement_locks,require_reduction_quality
from garment_analysis import digest
from reference_surface import areas,write_obj
from clean_reference import normals

CODE=['garment_simplification.py','reduce_fitted_garments.py','clean_reference.py','reference_surface.py','compare_af_bases.py','tools/density-reduction/simplify.mjs','tools/density-reduction/package.json','tools/density-reduction/package-lock.json']

def initialize(output):
    out=Path(output)
    if out.exists():raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True);(out/'code').mkdir()
    for p in CODE:
        dest=out/'code'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    stage=json.loads(Path('static-refit-stage.json').read_text())
    (out/'cases.json').write_text(json.dumps(dict(checkpoint=stage['folder'],checkpointManifestHash=digest('static-refit-stage.json'),cases=stage['cases'],codeHashes={p:digest(p) for p in CODE}),indent=2)+'\n')

def run_case(root,case,manifest):
    out=root/case['model']
    if out.exists():raise FileExistsError('Existing trial remains unchanged: '+str(out))
    out.mkdir();folder=Path(manifest['checkpoint'])/'gear'/case['model'];tick=time.perf_counter()
    paths=[folder/p for p in ['source-reference.npz','vanilla-reconstruction.npz','af-refit.npz','bindings.npz','config-original.json']]
    paths += [Path(manifest['checkpoint'])/'body-correspondence/references/AF-Fitting-reference.npz',Path(manifest['checkpoint'])/'body-correspondence/Body-atlas.npz',folder/'attachments.npz',folder/'analysis.json']
    hashes={str(p):digest(p) for p in paths};report=dict(model=case['model'],name=case['name'],status='running',inputHashes=hashes)
    try:
        assert all(digest(p)==h for p,h in manifest['codeHashes'].items()),'Frozen code changed'
        source=dict(np.load(paths[0]));high=dict(np.load(paths[1]));mesh=dict(np.load(paths[2]));binding=dict(np.load(paths[3]));cfg=json.loads(paths[4].read_text());af=dict(np.load(paths[5]));atlas=np.load(paths[6]);attachments=dict(np.load(paths[7]))
        analysis=json.loads(paths[8].read_text());extra=np.array([],int);history=[]
        for step in range(10):
            reduced,reduction=simplify(high,mesh,af,cfg.get('densityGroups'),out/('backend-'+str(step+1)),attachments,analysis=analysis,extra_locked=extra)
            audit=geometry_audit(high,mesh,reduced)
            history.append(dict(passNumber=step+1,additionalLockedVertices=len(extra),highToLowMaximumMm=audit['highToReducedMm']['maximum'],lowToHighMaximumMm=audit['reducedToHighMm']['maximum'],novelOrientationFlags=len(reduction['novelOrientationFlagFaces'])))
            print('Reduction check',history[-1],flush=True)
            update=refinement_locks(high,mesh,reduced,audit,reduction,extra)
            if np.array_equal(update,extra):break
            extra=update
        require_reduction_quality(audit,reduction)
        targets=movement_targets(reduced,binding,af,atlas['bodyTriangles'])
        np.savez_compressed(out/'mesh.npz',**reduced);np.savez_compressed(out/'movement-targets.npz',**targets)
        write_obj(out/'AF-density.obj',reduced['position'],reduced['triangles'],reduced['normal'],reduced['uv'],reduced['group'])
        quality=dict(sampledShapeErrorToleranceMm=1.,sampledShapePassed=max(audit['highToReducedMm']['maximum'],audit['reducedToHighMm']['maximum'])<=1.,collapsedTriangles=int((areas(reduced['position'][reduced['triangles']])<1e-9).sum()),densityWithinThreePercent=abs(reduction['measuredAFDensityFactor']-1)<=.03,novelOrientationFlags=len(reduction['novelOrientationFlagFaces']),history=history)
        report.update(status='candidate-for-shape-review' if quality['sampledShapePassed'] and not quality['collapsedTriangles'] and quality['densityWithinThreePercent'] and not quality['novelOrientationFlags'] else 'quality-review-required',reduction=reduction,audit=audit,quality=quality,sourceMovementWeightsRetained=True,afMovementTargetsSavedSeparately=True,afBoneNames=targets['afBoneNames'].tolist(),sourceReferencePath=str(paths[0]))
    except Exception as error:
        report.update(status='failed',error=str(error),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    assert all(digest(p)==h for p,h in hashes.items()),'An input resource changed'
    report['seconds']=time.perf_counter()-tick;(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(case['name'],report['status'],round(report['seconds'],2),report.get('audit',{}).get('highToReducedMm'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--initialize',action='store_true');p.add_argument('--only',nargs='*');a=p.parse_args();root=Path(a.output)
    if a.initialize:initialize(root)
    else:
        m=json.loads((root/'cases.json').read_text())
        for case in m['cases']:
            if not a.only or case['model'] in a.only:run_case(root,case,m)
