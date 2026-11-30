"""Compare general body/source-normal guided skin fitting on saved 2B."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_surface_reference import references,fit
from garment_analysis import digest
from garment_pipeline import export
from review_current_outfits import contacts
from garment_transfer_clearance import prepare,enforce
from render_garment_materials import calibration,material_frames
from reconstruct_gear_normals import GearNormalField
from compare_rebuilt_material_normals import MaterialSampler
from clean_reference import normals
from review_garment_batch import bounds_for
from surface_diagnostics import raster

OUT=Path('outputs/2b-surface-reference-v3')


def main(maximum_movement=2.,compare_capped=None,construction='separated',compare_label=None):
    if OUT.exists():raise ValueError('Keep prior trials intact')
    base=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');root=base/'run';current=Path('outputs/2b-body-field-v6/mls')
    paths=[root/'reconstruction/normal-map-reference.npz',current/'bindings.npz',current/'deformation/mesh.npz',root/'analysis.json',Path('outputs/generic-body-atlas-v1/atlas.npz'),base/'config.json']
    if compare_capped is not None:paths.append(Path(compare_capped))
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);b=np.load(paths[1]);g=dict(np.load(paths[2]));a=json.loads(paths[3].read_text());atlas=np.load(paths[4]);cfg=json.loads(paths[5].read_text());t=g['triangles'];q=g['position'];skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    OUT.mkdir();code=OUT/'code';code.mkdir()
    for file in ['garment_surface_reference.py','garment_compression_reference.py','garment_body_envelope.py','try_surface_reference.py','garment_transfer_clearance.py']:shutil.copy2(file,code/file)
    reports={};variants={}
    for mode in ['geometric','authored']:
        ref,meta=references(s,b,atlas,a,mode,construction=construction,target_position=q);new,data,report=fit(s['position'],q,t,a,ref,maximum_movement=maximum_movement)
        folder=OUT/mode;folder.mkdir();mesh=dict(g);mesh['position']=new;export(folder,mesh)
        np.savez_compressed(folder/'reference.npz',**ref);np.savez_compressed(folder/'fit.npz',**data)
        # Record new targets explicitly; this is an interior-target correction,
        # not a claim that the previous hard UV positions remain unchanged.
        nb={k:b[k].copy() for k in b.files};change=new-q
        nb['targetAnchor']+=change;nb['effectiveTargetAnchor']+=change
        nb['surfaceGuidedVertex']=np.isin(np.arange(len(q)),np.unique(t[skin]))
        np.savez_compressed(folder/'bindings.npz',**nb)
        pairs=contacts(new,t,skin);oldpairs=contacts(q,t,skin);cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
        uv=b['uvBackedVertex'].astype(bool);cloth=np.unique(t[~skin]);valid=ref['validFace']
        report.update(reference=meta,newSkinClothContactPairs=len(set(map(tuple,pairs.tolist()))-set(map(tuple,oldpairs.tolist()))),skinClothContactPairs=len(pairs),newReversedTriangles=int((np.sum(cross(q)*cross(new),axis=1)<=0).sum()),maximumClothingChangeMm=float(np.linalg.norm(new[cloth]-q[cloth],axis=1).max()),maximumInteriorUvTargetChangeMm=float(np.linalg.norm(change[uv],axis=1).max()),payloadUnchanged={k:np.array_equal(mesh[k],g[k]) for k in g if k!='position'},geometryAccepted=False,adoptedAsDefault=False)
        (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n');reports[mode]=report;variants[mode]=new
        print(mode,json.dumps(report),flush=True)
    render(s,a,cfg,q,variants,np.load(compare_capped)['position'] if compare_capped is not None else None,maximum_movement,compare_label,construction)
    assert all(digest(Path(p))==sha for p,sha in hashes.items())
    (OUT/'report.json').write_text(json.dumps(dict(cases=reports,inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},oldInputsHashVerifiedUnchanged=True),indent=2)+'\n')
    (OUT/'index.html').write_text('<meta charset="utf-8"><title>Surface-reference trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}a{color:skyblue}</style><h1>Body and source-normal surface reference</h1><p>Interior targets may move; UV correspondences, clothing edges and open/material joins remain fixed. Same source reconstruction and original normal textures. Separate trials, no production default change.</p><a href="report.json">Measurements</a><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')


def render(s,a,cfg,before,variants,capped=None,maximum_movement=2.,compare_label=None,construction='separated'):
    t=s['triangles'];center=s['position'][t].mean(1)
    roi=(center[:,1]>790)&(center[:,1]<965)&(abs(center[:,0])<190)&(abs(center[:,2])<135);ids=np.flatnonzero(roi)
    positions=[before,variants['geometric'] if capped is None else capped,variants['authored']];titles=['Shared body field', 'Geometry-normal reference' if capped is None else (compare_label or 'Previous / 2 mm limit'), ('Separated compression' if construction=='separated' else 'Legacy reference')+' / '+('uncapped' if maximum_movement is None else str(maximum_movement)+' mm')]
    points=np.concatenate([p[np.unique(t[roi])] for p in positions]);skin=np.zeros(len(t),bool);skin[a['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    frames=[material_frames(p,t,s,field,signs)[0] for p in positions];samplers=[MaterialSampler(s,field,f) for f in frames];n=[normals(p,t)[t] for p in positions];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for mapped in [True,False]:
        image=Image.new('RGB',(1500,1440),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['front','back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,p in enumerate(positions):
                def sample(f,bc):return samplers[col].sample(ids[f],bc)
                layer,_,_=raster(p[t[roi]],view,bounds,(500,390),vertex_normals=n[col][roi],normal_sampler=sample if mapped else None,face_colors=colors[roi],tight_bounds=True)
                image.paste(layer,(500*col,row*440+38));draw.text((500*col+8,row*440+8),view.title()+' / '+titles[col],font=font,fill='white')
        draw.text((12,1328),'Original normal maps ON at unchanged strengths.' if mapped else 'Normal maps OFF; freshly calculated smooth geometric normals.',font=font,fill='white')
        draw.text((12,1362),'Clean AF body supplies broad slopes. Source gear relative slopes preserve compression with tangential stretch.',font=font,fill='white')
        draw.text((12,1396),'Interior targets may change; clothing, material boundaries and open joins are fixed. Original meshes preserved.',font=font,fill='white')
        image.save(OUT/('comparison-mapped.png' if mapped else 'comparison-geometry.png'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default=str(OUT));parser.add_argument('--unlimited',action='store_true');parser.add_argument('--compare-capped');parser.add_argument('--compare-label');parser.add_argument('--construction',choices=['legacy','separated'],default='separated');args=parser.parse_args();OUT=Path(args.output)
    main(None if args.unlimited else 2.,args.compare_capped,args.construction,args.compare_label)
