"""Regenerate material views from completed geometry, preserving prior attempts."""
import argparse,json,shutil,time
from pathlib import Path
from garment_analysis import digest
from render_garment_materials import render_case

CODE=['rerender_garment_batch.py','render_garment_materials.py','compare_rebuilt_material_normals.py','reconstruct_gear_normals.py','normal_field.py','reference_surface.py','clean_reference.py','surface_diagnostics.py','review_garment_batch.py','render_af_comparison.py']


def initialize(root):
    root=Path(root);folder=root/'render-code'
    if folder.exists():raise ValueError('Existing render snapshot must remain immutable')
    folder.mkdir()
    for name in CODE:shutil.copy2(name,folder/name)
    (root/'render-version.json').write_text(json.dumps(dict(codeHashes={name:digest(name) for name in CODE},scope='Final normal-mapped renders only. Geometry and saved analyses are not rerun or modified. Initial renderer attempts and original geometry code snapshots remain preserved.'),indent=2)+'\n')


def run(root,only=None):
    root=Path(root);version=json.loads((root/'render-version.json').read_text());assert all(digest(name)==sha for name,sha in version['codeHashes'].items())
    for case in json.loads((root/'cases.json').read_text())['cases']:
        if only and case['model'] not in only:continue
        folder=Path(case['folder']);r=json.loads((folder/'result.json').read_text());m=json.loads((folder/'run/run.json').read_text())
        if 'geometry-review' not in m['completedStages']:raise ValueError('Cannot substitute an incomplete geometry attempt: '+case['model'])
        if r['status']!='current-preview-complete' and r.get('failedStage')!='render':raise ValueError('Only render failures may be recovered')
        if r.get('renderVersion'):raise ValueError('Final render already recorded')
        final=Path(r.get('finalMesh') or folder/'run/deformation/mesh.npz');protected=[final,folder/'run/reconstruction/normal-map-reference.npz',folder/'run/analysis.json'];hashes={str(p):digest(p) for p in protected}
        assert all(digest(p)==sha for p,sha in m['inputHashes'].items())
        history=folder/'render-history/initial';history.mkdir(parents=True)
        for name in ['result.json','shape-comparison.png','contact-row.png','normal-map-render.json']:
            p=folder/name
            if p.exists():shutil.copy2(p,history/name)
        shutil.copy2(folder/'run/run.json',history/'run.json');tick=time.perf_counter();render_case(dict(case,finalMesh=str(final)));seconds=time.perf_counter()-tick
        assert all(digest(p)==sha for p,sha in hashes.items())
        r.update(status='current-preview-complete',finalMesh=str(final),renderVersion=version,renderHistory=str(history),geometryUnchangedForRerender=hashes,seconds=r['seconds']+seconds)
        for key in ['failedStage','error','traceback']:r.pop(key,None);m.pop(key,None)
        if 'fresh-render' in m['seconds']:m['seconds']['initial-render']=m['seconds']['fresh-render']
        m['seconds']['fresh-render']=seconds
        if 'fresh-render' not in m['completedStages']:m['completedStages'].append('fresh-render')
        m.update(status='completed-shape-preview',finalMesh=str(final),renderCodeHashes=version['codeHashes'],renderHistory=str(history))
        mapped=json.loads((folder/'normal-map-render.json').read_text());mapped['renderCodeHashes']=version['codeHashes'];(folder/'normal-map-render.json').write_text(json.dumps(mapped,indent=2)+'\n')
        (folder/'run/run.json').write_text(json.dumps(m,indent=2)+'\n');(folder/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(case['name'],'normal-mapped render complete',round(seconds,1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root');parser.add_argument('--initialize',action='store_true');parser.add_argument('--only',nargs='*');args=parser.parse_args()
    if args.initialize:initialize(args.root)
    else:run(args.root,args.only)
