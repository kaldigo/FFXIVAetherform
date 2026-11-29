"""Fresh reconstruction of saved garments using automatically analyzed free rims."""
import json,time,traceback,contextlib,argparse,shutil
from pathlib import Path
import numpy as np
from garment_analysis import incidence,chains,digest
from garment_free_rims import detect_free_rims
from garment_topology import weld_garment
from garment_pipeline import reconstruct

ROOT=Path('outputs/detected-free-rims-v1')
ENGINE=['garment_pipeline.py','reconstruction_boundary_curves.py','reconstruct_normal_map.py','reconstruct_gear_normals.py','reference_surface.py','reconstruction_layers.py']


def run(output=None,models=None,reuse_roots=()):
    global ROOT
    if output:ROOT=Path(output)
    if ROOT.exists():raise ValueError('Use a new output directory')
    ROOT.mkdir(parents=True);rows=[]
    cases=json.loads(Path('outputs/nine-outfit-current-v1/cases.json').read_text())['cases']
    if models:cases=[c for c in cases if c['model'] in models]
    engine_hashes={p:digest(p) for p in ENGINE}
    (ROOT/'code-hashes.json').write_text(json.dumps({p:digest(p) for p in ['review_detected_rims.py','garment_free_rims.py']+ENGINE},indent=2)+'\n')
    for case in cases:
        base=Path(case['folder'])/'run';out=ROOT/case['model'];out.mkdir();tick=time.perf_counter()
        source=base/'prepared/source-reference.npz';control=base/'prepared/control.npz';s=np.load(source);a=json.loads((base/'analysis.json').read_text());v,t=weld_garment(s)
        curves,report=detect_free_rims(v,t,s['sourceMaterial'],a['materialRoles'],incidence(t),chains)
        a.update(reconstructionBoundaryCurves=curves,freeRimAnalysis=report)
        (out/'analysis.json').write_text(json.dumps(a,indent=2)+'\n');c=json.loads(Path(case['config']).read_text())
        row=dict(model=case['model'],name=case['name'],detectedCurves=len(curves),engineHashes=engine_hashes,inputHashes={str(p):digest(p) for p in [source,control,base/'analysis.json']})
        try:
            if not curves:row['status']='unchanged-no-confident-free-rims'
            else:
                reused=None
                for previous_root in reuse_roots:
                    previous=Path(previous_root)/case['model'];result=previous/'report.json'
                    if not result.exists():continue
                    saved=json.loads(result.read_text());saved_analysis=json.loads((previous/'analysis.json').read_text())
                    if saved.get('status')=='reconstructed' and saved.get('engineHashes')==engine_hashes and saved_analysis.get('reconstructionBoundaryCurves')==curves and saved.get('inputHashes')==row['inputHashes']:
                        reused=previous;break
                if reused:
                    shutil.copytree(reused/'reconstruction',out/'reconstruction');row['reusedEquivalentCurveReconstruction']=str(reused)
                else:
                    with (out/'reconstruction.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        reconstruct(source,control,out/'analysis.json',c['snapshot'],c['assets'],out/'reconstruction')
                new=np.load(out/'reconstruction/normal-map-reference.npz');old=np.load(base/'reconstruction/normal-map-reference.npz');movement=np.linalg.norm(new['position']-old['position'],axis=1)
                r=json.loads((out/'reconstruction/boundary-reconstruction-report.json').read_text())
                row.update(status='reconstructed',appliedCurves=len(r['curves']),deferredCurves=r['deferredCurves'],maximumMovementMm=float(movement.max()),nativeMovementMm=float(movement[new['fixedNativeVertex']].max()),payloadUnchanged={k:np.array_equal(new[k],old[k]) for k in ['triangles','uv','weights','boneNames','sourceFace','sourceBarycentric']})
        except Exception as error:row.update(status='reconstruction-rejected',error=str(error),traceback=traceback.format_exc())
        assert all(digest(p)==h for p,h in row['inputHashes'].items())
        row['seconds']=time.perf_counter()-tick;rows.append(row);(out/'report.json').write_text(json.dumps(row,indent=2)+'\n');(ROOT/'report.json').write_text(json.dumps(rows,indent=2)+'\n');print(case['name'],row['status'],round(row['seconds'],1),row.get('error',''),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output');p.add_argument('--models',nargs='*');p.add_argument('--reuse-roots',nargs='*',default=[]);a=p.parse_args();run(a.output,a.models,a.reuse_roots)
