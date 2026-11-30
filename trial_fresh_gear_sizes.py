"""Controlled chest-size trials using exact native AF preset correspondence."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from compare_af_bases import load_af,compatible_occurrences
from reference_surface import load_snapshot,mesh_arrays
from clean_reference import normals


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(base,output):
    base=Path(base).resolve();out=Path(output).resolve();out.mkdir(exist_ok=False)
    model='c0201e0485_top';old=base/'new'/model
    cfg=json.loads((old/'config.json').read_text());atlas=dict(np.load(cfg['bodyAtlas']));body=dict(np.load(cfg['finalDensityReference']))
    resources=Path('../.work/resolver-preparation-20261118/bodies').resolve()
    original=load_af(resources/'af_top_01.json');top=body['group']=='top';tri=body['triangles'][top]
    np.testing.assert_array_equal(body['uv'][top],original['uv'])
    input_paths=[Path(cfg['bodyAtlas']),Path(cfg['finalDensityReference']),resources/'af_top_01.json']
    before={str(p):digest(p) for p in input_paths};records=[]
    for size,preset in [('medium','af_top_02'),('large','af_top_03')]:
        target_path=resources/(preset+'.json');target=load_af(target_path)
        if not compatible_occurrences(original,target):raise ValueError('Preset topology or UV occurrence correspondence differs')
        root=out/size;root.mkdir();resource=root/'body';resource.mkdir()
        delta=target['position']-original['position'];sums=np.zeros_like(body['position']);counts=np.zeros(len(sums),int)
        np.add.at(sums,tri.ravel(),delta.reshape(-1,3));np.add.at(counts,tri.ravel(),1)
        shift=sums/np.maximum(counts,1)[:,None]
        alias_error=float(np.linalg.norm(shift[tri]-delta,axis=2).max())
        if alias_error>1e-5:raise ValueError('Size morph disagrees across welded occurrences')
        variant={k:v.copy() for k,v in body.items()};variant['position']=body['position']+shift
        variant['sourcePosition']=body['sourcePosition']+shift
        new_normals=normals(variant['position'],variant['triangles'])[variant['triangles']]
        variant['normal'][top]=new_normals[top]
        snapshot,raw,meshes=load_snapshot(target_path);mesh=next(m for m in meshes if m['id']==0)
        _,_,_,weights=mesh_arrays(snapshot,raw,mesh,list(map(str,body['boneNames'])))
        variant['weights'][top]=weights
        # The original body's fitting cleanup is carried as its displacement
        # from the native preset. This is a controlled size-morph experiment;
        # it is not a separately reviewed Medium/Large fitting-envelope cleanup.
        np.testing.assert_allclose(variant['position'][tri]-target['position'],body['position'][tri]-original['position'],atol=1e-10)
        np.testing.assert_array_equal(variant['position'][body['triangles'][~top]],body['position'][body['triangles'][~top]])
        body_path=resource/'fitting-body.npz';np.savez_compressed(body_path,**variant)
        modified={k:v.copy() for k,v in atlas.items()};modified['targetPosition']=variant['position'];modified['targetNormal']=variant['normal']
        atlas_path=resource/'atlas.npz';np.savez_compressed(atlas_path,**modified)
        case=root/'new'/model;case.mkdir(parents=True);c=dict(cfg,bodyAtlas=str(atlas_path),finalDensityReference=str(body_path),output=str(case/'geometry'))
        (case/'config.json').write_text(json.dumps(c,indent=2)+'\n')
        record=dict(size=size,sourceSnapshot=str(target_path),sourceHash=target['sha256'],presetAliasErrorMm=alias_error,
                    sizeMorphMaximumMm=float(np.linalg.norm(shift,axis=1).max()),legsUnchanged=True,
                    fittingCleanup='Small fitting cleanup retained as displacement on native size preset; not separately reviewed for this size',
                    constructionSupportAvailable=False,body=str(body_path),atlas=str(atlas_path))
        (resource/'report.json').write_text(json.dumps(record,indent=2)+'\n')
        with (case/'pipeline.log').open('w') as log:
            subprocess.run([sys.executable,'-u','benchmark_refit_replacement.py','new-case','--output',str(root),'--model',model,'--skip-movement'],stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((case/'result.json').read_text());record['status']=result['status'];records.append(record)
        print(size,result['status'],round(result['totalWallSeconds'],2),flush=True)
        if result['status']=='failed':raise RuntimeError(result['error'])
        # All presentation inputs come from the same fresh extraction, never
        # an earlier Faire Joi refit. Solver results remain isolated by size.
        (root/'vanilla').mkdir();shutil.copy2(base/'vanilla/receipt.json',root/'vanilla/receipt.json')
        subprocess.run([sys.executable,'render_fresh_gear_trial.py','--root',str(root),'--model',model],check=True)
        a=np.load(old/'geometry/prepared/source-reference.npz');b=np.load(case/'geometry/prepared/source-reference.npz')
        np.testing.assert_array_equal(a['sourcePosition'],b['sourcePosition'])
        np.testing.assert_array_equal(np.load(old/'geometry/reconstruction/normal-map-reference.npz')['triangles'],np.load(case/'geometry/reconstruction/normal-map-reference.npz')['triangles'])
        shutil.copy2(base/'review/components.npz',root/'review/components.npz')
        subprocess.run([sys.executable,'inspect_fresh_gear_details.py','--root',str(root),'--model',model,'--labels','773','775','774','--host','772'],stdout=subprocess.DEVNULL,check=True)
        (out/'results.json').write_text(json.dumps(records,indent=2)+'\n')
    for p,sha in before.items():
        if digest(p)!=sha:raise ValueError('Accepted resource changed: '+p)
    (out/'input-preservation.json').write_text(json.dumps(before,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',default='outputs/faire-joi-fresh-v1');p.add_argument('--output',default='outputs/faire-joi-sizes-v1');a=p.parse_args();run(a.base,a.output)
