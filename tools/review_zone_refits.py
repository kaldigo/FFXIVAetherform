"""Fresh, isolated zone refit trials; never writes an installed mod or release."""
import argparse,json,sys,shutil,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_refit import prepare_source,refit
from render_zone_refit import render
from zone_refit import load_graph
from zone_motion import probe


def run(analysis_root,output,sizes,selected,attempt,reuse):
    analysis_root=Path(analysis_root);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    workspace=ROOT.parent;resources=workspace/'Aetherform Refit Tool/outputs'
    portable=resources/'portable-runtime-0.4.0.39/runtime/engine'
    receipts={r['model']:r for r in json.loads((analysis_root/'source-inputs.json').read_text())}
    cases=json.loads((ROOT/'tools/zone-test-set.json').read_text())['cases']
    if selected and 'ruffled-dress' in selected:
        case=dict(id='ruffled-dress',name='Alternative Ruffled Dress',model='c0201e6264_top');cases.append(case)
        snapshot=portable/'data/analysis'/case['model']/'snapshot.json';data=json.loads(snapshot.read_text())
        source=Path(data['sourcePath']);source=source if source.is_absolute() else portable/source
        receipts[case['model']]=dict(snapshot=str(snapshot),source=str(source))
    if selected:cases=[c for c in cases if c['id'] in selected]
    records=[]
    for case in cases:
        folder=out/case['id'];folder.mkdir(exist_ok=True)
        try:
            r=receipts[case['model']];snapshot=folder/'input/snapshot.json';snapshot.parent.mkdir(exist_ok=True)
            data=json.loads(Path(r['snapshot']).read_text());data['sourcePath']=r['source'];snapshot.write_text(json.dumps(data))
            assets=folder/'input/materials';assets.mkdir(exist_ok=True)
            original=Path(r['snapshot']).parent/'materials/materials.json'
            if not original.exists():original=resources/'ten-piece-generic-v1'/case['model']/'assets/materials.json'
            if not original.exists():original=portable/'data/analysis'/case['model']/'materials/materials.json'
            shutil.copyfile(original,assets/'materials.json')
            auxiliary=original.parent
            if not (auxiliary/'model-hashes.json').exists():auxiliary=resources/'ten-piece-generic-v1'/case['model']/'assets'
            hashes=json.loads((auxiliary/'model-hashes.json').read_text())
            if hashes['gear']!=data['sha256']:raise ValueError('Material constants belong to another native source')
            for constants in auxiliary.glob('*.constants'):shutil.copyfile(constants,assets/constants.name)
            shutil.copyfile(auxiliary/'model-hashes.json',assets/'model-hashes.json')
            prepared=folder/'prepared-source'
            for root in reuse:
                previous=Path(root)/case['id']/'prepared-source'
                files=['prepared/source-reference.npz','prepared/control.npz','prepared/density-report.json','reconstruction/normal-map-reference.npz']
                if not prepared.exists() and all((previous/f).exists() for f in files):
                    for name in files:
                        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(previous/name,target)
                    break
            zone_path=analysis_root/'test-set'/case['id']/'analysis.json'
            if not zone_path.exists():zone_path=analysis_root/case['id']/'analysis.json'
            zones=json.loads(zone_path.read_text())
            prepare_source(snapshot,assets,portable/'data/assets/d4eb28c38b260da5097e-fitting-density-reference.npz',zones,prepared)
            for size in sizes:
                destination=folder/attempt/size;result_path=destination/'result.json'
                if destination.exists() and not result_path.exists():
                    sequence=1
                    while destination.with_name(size+f'-interrupted-{sequence}').exists():sequence+=1
                    destination.rename(destination.with_name(size+f'-interrupted-{sequence}'))
                result=json.loads(result_path.read_text()) if result_path.exists() else refit(prepared,resources/f'runtime-body-{size}-v1/atlas.npz',destination)
                record=dict(case=case['id'],size=size,status=result['status'],reasons=result.get('declineReasons',[]),seconds=result['seconds'])
                records.append(record);print(json.dumps(record),flush=True)
                if size=='medium' and not (destination/'comparison.png').exists():render(prepared,destination)
                if size=='medium' and not (destination/'pose-probes.json').exists():probe(prepared,destination,resources/'motion-assets/vanilla-c0201-rig.json',load_graph(prepared),zones)
        except Exception as error:
            traceback.print_exc();record=dict(case=case['id'],status='preparation-declined',error=str(error));records.append(record);print(json.dumps(record),flush=True)
        (out/'summary.json').write_text(json.dumps(dict(experimental=True,installedFilesChanged=False,cases=records),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis-root',required=True);p.add_argument('--output',required=True);p.add_argument('--sizes',nargs='+',default=['small','medium','large']);p.add_argument('--cases',nargs='+');p.add_argument('--attempt',default='trial-1');p.add_argument('--reuse',nargs='*',default=[]);a=p.parse_args();run(a.analysis_root,a.output,a.sizes,a.cases,a.attempt,a.reuse)
