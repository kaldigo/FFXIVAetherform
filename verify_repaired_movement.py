"""Recheck movement on corrected reductions without changing timed results."""
import argparse,json,shutil,time,traceback
from pathlib import Path
from trial_movement_conversion import run as movement


def run(study,reductions,output):
    study=Path(study);reductions=Path(reductions);out=Path(output);out.mkdir(parents=True,exist_ok=False);records=[]
    for job in json.loads((study/'study.json').read_text())['jobs']:
        model=job['model'];reduced=reductions/model
        if not (reduced/'report.json').exists():continue
        case=Path(job['folder']);result=json.loads((case/'result.json').read_text());cfg=json.loads((case/'config.json').read_text());g=case/'geometry'
        target=out/model;resources=target/'resources';resources.mkdir(parents=True);low=target/'reduction';low.mkdir()
        shutil.copy2(reduced/'mesh.npz',low/'mesh.npz')
        from garment_simplification import movement_targets
        import numpy as np
        af=np.load(cfg['finalDensityReference']);atlas=np.load(cfg['bodyAtlas']);binding=np.load(g/'bindings/bindings.npz')
        np.savez_compressed(low/'movement-targets.npz',**movement_targets(np.load(low/'mesh.npz'),binding,af,atlas['bodyTriangles']))
        mapping={'source-reference.npz':g/'prepared/source-reference.npz','vanilla-reconstruction.npz':g/'reconstruction/normal-map-reference.npz','af-refit.npz':Path(result['finalHighMesh']),'bindings.npz':g/'bindings/bindings.npz','attachments.npz':g/'refit/attachments.npz','analysis.json':g/'analysis.json','construction-policy.json':Path(cfg['constructionAnalysis'])}
        for name,p in mapping.items():shutil.copy2(p,resources/name)
        tick=time.perf_counter();record=dict(model=model,scope='Saved corrected reduction, separate movement correctness check; not fresh end-to-end timing.')
        try:
            movement(target/'movement',model,resources,low)
            record.update(status='weighted-mesh-candidate',finalMesh=str((target/'movement/converted.npz').resolve()),report=str((target/'movement/report.json').resolve()))
        except Exception as error:record.update(status='failed',error=str(error),traceback=traceback.format_exc())
        record['seconds']=time.perf_counter()-tick;(target/'result.json').write_text(json.dumps(record,indent=2));records.append(record);print('REPAIRED MOVEMENT',model,record['status'],flush=True)
    (out/'summary.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--reductions',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.study,a.reductions,a.output)
