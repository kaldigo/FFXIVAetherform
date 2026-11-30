"""Separate displacement-filter trials on the pre-reference 2B candidate."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_field_smoothing import smooth
from garment_pipeline import export,read_analysis
from garment_analysis import digest
from review_current_outfits import contacts
from review_garment_batch import bounds_for
from render_garment_materials import calibration,material_frames
from reconstruct_gear_normals import GearNormalField
from compare_rebuilt_material_normals import MaterialSampler
from clean_reference import normals
from surface_diagnostics import raster


def render(folder,s,a,cfg,variants,titles):
    t=s['triangles'];c=s['position'][t].mean(1)
    roi=(c[:,1]>790)&(c[:,1]<965)&(abs(c[:,0])<190)&(abs(c[:,2])<135);ids=np.flatnonzero(roi)
    points=np.concatenate([v[np.unique(t[roi])] for v in variants]);skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    colors=np.where(skin[:,None],[111,173,195],[220,180,115])
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    samplers=[MaterialSampler(s,field,material_frames(v,t,s,field,signs)[0]) for v in variants]
    geon=[normals(v,t)[t] for v in variants];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    for mapped in [True,False]:
        image=Image.new('RGB',(500*len(variants),1440),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['front','back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,v in enumerate(variants):
                def sample(f,bary):return samplers[col].sample(ids[f],bary)
                layer,_,_=raster(v[t[roi]],view,bounds,(500,390),vertex_normals=geon[col][roi],normal_sampler=sample if mapped else None,face_colors=colors[roi],tight_bounds=True)
                image.paste(layer,(500*col,row*440+38));draw.text((500*col+8,row*440+8),view.title()+' / '+titles[col],font=font,fill='white')
        draw.text((12,1330),'Original normal maps ON, unchanged strengths.' if mapped else 'Maps OFF; fresh geometric smooth normals.',font=font,fill='white')
        draw.text((12,1364),'Displacement field filtered on source topology. Clothing and open/material edges fixed.',font=font,fill='white')
        draw.text((12,1398),'Existing meshes unchanged. Interior mapped positions can move; UV coordinates retained.',font=font,fill='white')
        image.save(folder/('comparison-mapped.png' if mapped else 'comparison-geometry.png'))


def run(output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a fresh output directory')
    folder.mkdir();root=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');run=root/'run'
    paths=[run/'reconstruction/normal-map-reference.npz',Path('outputs/2b-body-field-v6/mls/deformation/mesh.npz'),run/'analysis.json',root/'config.json']
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);baseline=np.load(paths[1]);a=read_analysis(paths[2]);cfg=json.loads(paths[3].read_text())
    t=s['triangles'];p=s['position'];q=baseline['position'];skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    code=folder/'code';code.mkdir()
    for name in ['garment_field_smoothing.py','try_field_smoothing.py']:shutil.copy2(name,code/name)
    before_pairs=set(map(tuple,contacts(q,t,skin).tolist()));reports={};variants=[q];titles=['Before / restored baseline']
    for radius in [12.,20.]:
        start=time.perf_counter();key=f'radius-{int(radius)}';out=folder/key;out.mkdir()
        v,data,meta=smooth(p,q,t,skin,np.zeros(len(p),bool),radius=radius,taper=6.)
        proposal=v.copy();pairs=set(map(tuple,contacts(v,t,skin).tolist()))
        # Contact backoff is trial-wide and reported, never silently accepted.
        contact_fraction=1.
        while pairs-before_pairs and contact_fraction>1/128:
            contact_fraction*=.5;v=q+contact_fraction*(proposal-q);pairs=set(map(tuple,contacts(v,t,skin).tolist()))
        if pairs-before_pairs:raise ValueError('New skin/clothing crossings remain')
        final={k:baseline[k] for k in baseline.files};final['position']=v;export(out,final)
        data['movementMm']=np.linalg.norm(v-q,axis=1);np.savez_compressed(out/'field.npz',**data)
        cross=lambda x:np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
        move=data['movementMm'];free=~data['protectedVertex']
        meta.update(contactBackoffFraction=contact_fraction,maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[free],95)),
                    newSkinClothContactPairs=len(pairs-before_pairs),skinClothContactPairs=len(pairs),newReversedTriangles=int((np.sum(cross(q)*cross(v),axis=1)<=0).sum()),
                    payloadUnchanged={k:np.array_equal(final[k],baseline[k]) for k in baseline.files if k!='position'},
                    seconds=time.perf_counter()-start,adoptedAsDefault=False)
        (out/'report.json').write_text(json.dumps(meta,indent=2)+'\n');reports[key]=meta;variants.append(v);titles.append(f'Filtered field / {int(radius)} mm')
        print(key,json.dumps(meta),flush=True)
    render(folder,s,a,cfg,variants,titles)
    assert all(digest(p)==sha for p,sha in hashes.items())
    report=dict(inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},cases=reports,oldInputsHashVerifiedUnchanged=True,adoptedAsDefault=False)
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Deformation field smoothing</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>2B deformation field smoothing trial</h1><p>Before, 12 mm and 20 mm source-geodesic affine filtering. Original source geometry retained; no body-normal reference construction. Existing meshes unchanged.</p><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
