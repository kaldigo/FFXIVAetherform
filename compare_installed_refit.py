"""Read-only installed Penumbra refit comparison against both runtime routes."""
import argparse,json,subprocess,time
from pathlib import Path
from refit_routing import digest
from run_refit import from_pipeline,execute

ROOT=Path(__file__).resolve().parent

def run(output):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    model='c0201e0649_dwn';gamepath='chara/equipment/e0649/model/'+model+'.mdl'
    mod=Path('D:/Games/Mods/Penumbra/AF Vanilla Fit '+model);meta=mod/'meta.json';data=json.loads(meta.read_text());fit=next(g for g in data['Groups'] if g['Name']=='Fit')
    selected=fit['Options'][fit['DefaultSettings']];installed=mod/selected['Files'][gamepath]
    af=Path('D:/Games/Mods/Penumbra/Aetherform');afmeta=af/'meta.json';body=json.loads(afmeta.read_text())
    chest='Yiggle - Medium';legs='Yiggle - Medium - B';toggles=['Hip Dips','Soft Butt']
    if not all(name in selected['Name'] for name in [chest,legs,*toggles]):raise ValueError('Saved refit options changed; reassess selected body settings')
    targets={}
    for slot,group,name in [('_top','Chest - Smallclothes',chest),('_dwn','Legs - Smallclothes',legs)]:
        entry=next(o for g in body['Groups'] if g['Name']==group for o in g['Options'] if o['Name']==name)
        targets[slot]=str(af/entry['Files']['chara/equipment/e0000/model/c0201e0000'+slot+'.mdl'])
    cfg=ROOT/'outputs/uniform-one-density-ten-v2/1x/new'/model/'config.json'
    settings=ROOT/'outputs/refit-routing-v1/legacy-settings.json';bundle=ROOT/'outputs/refit-routing-v1/ten-inputs'/(model+'.json')
    prototype=from_pipeline(cfg,settings,out/'unused');prototype['legacy'].update(targets=targets,chestOption=chest,legOption=legs,legOptions=toggles,slot='_dwn')
    paths=[meta,afmeta,installed,Path(prototype['source']),cfg,settings,bundle,*map(Path,targets.values())]
    hashes={str(p):digest(p) for p in paths}
    report=dict(model=model,name=data['Name'],installedMod=str(mod),installedModel=str(installed),installedOption=selected['Name'],bodySettings=dict(chest=chest,legs=legs,toggles=toggles,targets=targets),inputHashes=hashes,jobs={})
    for label in ['without-analysis','with-analysis']:
        request={**prototype,'legacy':dict(prototype['legacy']),'output':str(out/label)}
        if label=='with-analysis':request['analysis']=str(bundle)
        else:request.pop('analysis',None);request['legacy'].pop('classification',None)
        (out/(label+'-request.json')).write_text(json.dumps(request,indent=2)+'\n')
        start=time.perf_counter();result=execute(request);seconds=time.perf_counter()-start
        expected='analyzed' if label=='with-analysis' else 'legacy'
        if result['route']['executableSolver']!=expected:raise ValueError('Comparison route unexpectedly fell back: '+json.dumps(result))
        report['jobs'][label]=dict(result=result,wallSeconds=seconds)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(label,round(seconds,2),result['route']['executableSolver'],flush=True)
    manifest=[dict(id='installed',path=str(installed))]+[dict(id=label,path=j['result']['finalModel']) for label,j in report['jobs'].items()]
    (out/'snapshot-inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    bridge=ROOT.parent/'FFXIVAetherform/tools/resolver-representation/bin/Debug/net10.0-windows/AssetBridge.dll'
    subprocess.run(['dotnet',str(bridge),str(out/'snapshot-inputs.json'),str(out/'snapshots')],check=True)
    for path,sha in hashes.items():
        if digest(path)!=sha:raise ValueError('Comparison input changed: '+path)
    report.update(installedFilesUnchanged=True,independentReadback=json.loads((out/'snapshots/bridge-report.json').read_text()))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def review(output):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from review_refit_benchmark import old_mesh,geometry_audit
    from reconstruct_gear_normals import GearNormalField
    from compare_rebuilt_material_normals import MaterialSampler
    from compare_af_bases import closest_surface,stats
    from review_garment_batch import bounds_for
    from surface_diagnostics import raster
    from reference_surface import areas
    out=Path(output).resolve();report=json.loads((out/'report.json').read_text());model=report['model']
    cfg=json.loads((ROOT/'outputs/uniform-one-density-ten-v2/1x/new'/model/'config.json').read_text())
    source=dict(np.load(out/'with-analysis/new'/model/'geometry/prepared/source-reference.npz'))
    materials=json.loads((Path(cfg['assets'])/'materials.json').read_text());normal_field=GearNormalField(source,cfg['snapshot'],cfg['assets'])
    datasets={key:old_mesh(out/'snapshots'/(key+'.json'),materials) for key in ['installed','without-analysis','with-analysis']}
    labels={'installed':'Installed Penumbra refit','without-analysis':'No analysis / updated fallback','with-analysis':'Analysis / new 1x runtime'}
    report['geometry']={};report['sampledDifferenceFromInstalledMm']={};samplers={}
    for key,d in datasets.items():
        if np.any((d['material']<0)&~d['skin']):raise ValueError('Unmapped output clothing material')
        if not np.isfinite(d['position']).all():raise ValueError('Nonfinite decoded geometry')
        audit,pairs=geometry_audit(d['position'],d['triangles'],d['skin']);report['geometry'][key]=audit
        samplers[key]=MaterialSampler(dict(uv=d['uv'],sourceMaterial=np.where(d['skin'],-1,d['material']),sourceFace=np.arange(len(d['triangles']))),normal_field,(d['normal'],d['tangent'],d['binormal'])).sample
    rng=np.random.default_rng(52131)
    def sample(d,skin,count=6000):
        tri=d['position'][d['triangles'][d['skin']==skin]];a=areas(tri);chosen=rng.choice(len(tri),count,p=a/a.sum());uv=rng.random((count,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
        bc=np.c_[1-uv.sum(1),uv];return np.einsum('ni,nij->nj',bc,tri[chosen])
    for key in ['without-analysis','with-analysis']:
        report['sampledDifferenceFromInstalledMm'][key]={}
        for skin,role in [(True,'skin'),(False,'clothing')]:
            distances=[]
            for a,b in [('installed',key),(key,'installed')]:
                d=datasets[b];distance,_,_=closest_surface(sample(datasets[a],skin),d['position'][d['triangles'][d['skin']==skin]]);distances.extend(distance)
            report['sampledDifferenceFromInstalledMm'][key][role]=stats(distances)
    points=np.concatenate([d['position'] for d in datasets.values()]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    for mapped,name,closeup in [(True,'comparison.png',False),(False,'geometry.png',False),(True,'closeups.png',True)]:
        sheet=Image.new('RGB',(1500,1190),'#18202a');draw=ImageDraw.Draw(sheet)
        framing=points[points[:,1]>points[:,1].max()-.4*np.ptp(points[:,1])] if closeup else points
        for row,view in enumerate(['front','back','side']):
            bounds=bounds_for(framing,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,(key,d) in enumerate(datasets.items()):
                colors=np.where(d['skin'][:,None],[111,173,195],[220,180,115])
                # Zero-area source faces contribute no pixels. Retain them in
                # the model/audit; omit only from this strict rasterizer input.
                valid=np.flatnonzero(areas(d['position'][d['triangles']])>1e-10)
                sampler=(lambda f,b,_key=key,_ids=valid:samplers[_key](_ids[f],b)) if mapped else None
                tile,_,_=raster(d['position'][d['triangles'][valid]],view,bounds,(500,335),normal_sampler=sampler,vertex_normals=d['normal'][valid],face_colors=colors[valid],tight_bounds=True)
                sheet.paste(tile,(col*500,row*375+40));draw.text((col*500+10,row*375+10),view.title()+' / '+labels[key],font=font,fill='white')
        draw.text((12,1130),'2B leggings: Yiggle Medium / Medium-B / Hip Dips / Soft Butt. Same camera, scale and lighting.',font=font,fill='white')
        draw.text((12,1157),'Clothing normal maps ON; skin maps OFF in every column.' if mapped else 'Geometry only: stored output smooth normals; all texture normal maps OFF.',font=font,fill='white');sheet.save(out/name)
    report['reviewScope']='Decoded native game models, LOD0 rest pose. Same body settings as saved installed Fit default. Original clothing normal textures with actual stored UV/TBN. AF skin maps disabled consistently. Diagnostic lighting, no game PBR/alpha/animation. Sampled symmetric surface distances are differences from an older fit, not errors against ground truth. Proper crossing pair counts depend on mesh density and are not visible penetration depths.'
    for path,sha in report['inputHashes'].items():
        if digest(path)!=sha:raise ValueError('Installed comparison input changed: '+path)
    report['installedFilesUnchanged']=True;(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['geometry','sampledDifferenceFromInstalledMm']},indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--review-only',action='store_true');a=p.parse_args()
    if not a.review_only:run(a.output)
    review(a.output)
