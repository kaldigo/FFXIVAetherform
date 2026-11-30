"""Separate before/after trial on the saved neutral 2B refit; no mesh overwrite."""
import json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_transfer_variation import trial
from garment_pipeline import export
from garment_analysis import digest
from garment_geometry import operator
from reference_surface import areas
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from review_current_outfits import contacts


BASE=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn')
OUT=Path('outputs/2b-transfer-variation-v1')


def main():
    if OUT.exists():raise ValueError('Keep previous trial intact; use a new output folder')
    root=BASE/'run';inputs=[root/'reconstruction/normal-map-reference.npz',root/'deformation/mesh.npz',root/'refit/attachments.npz',root/'analysis.json',BASE/'config.json']
    hashes={str(p):digest(p) for p in inputs};s=np.load(inputs[0]);g=dict(np.load(inputs[1]));b=np.load(inputs[2]);a=json.loads(inputs[3].read_text());cfg=json.loads(inputs[4].read_text());p=s['position'];q=g['position'];t=g['triangles']
    result,data,report=trial(p,q,t,b['bodyRotation'],a,b['uvBackedVertex'])
    OUT.mkdir();shutil.copy2('garment_transfer_variation.py',OUT/'solver-code.py');shutil.copy2('try_2b_transfer_variation.py',OUT/'review-code.py')
    g['position']=result;export(OUT,g);np.savez_compressed(OUT/'correction.npz',**data)
    skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    old_contacts=contacts(q,t,skin);new_contacts=contacts(result,t,skin)
    before=set(map(tuple,old_contacts.tolist()));after=set(map(tuple,new_contacts.tolist()))
    report.update(inputHashes=hashes,codeHashes={name:digest(OUT/name) for name in ['solver-code.py','review-code.py']},newSkinClothContactPairs=len(after-before),existingSkinClothContactPairs=len(before),minimumAreaMm2=float(areas(result[t]).min()),payloadUnchanged={key:np.array_equal(g[key],np.load(inputs[1])[key]) for key in g if key!='position'},geometryAccepted=False,adoptedAsDefault=False)
    # Retain the original feature and UV pins explicitly; clothing never moves.
    uv=b['uvBackedVertex'].astype(bool);report['maximumUvAttachmentChangeMm']=float(np.linalg.norm(result[uv]-q[uv],axis=1).max())
    cloth=np.unique(t[~skin]);report['maximumClothingChangeMm']=float(np.linalg.norm(result[cloth]-q[cloth],axis=1).max())
    sv=np.unique(t[skin]);report['skinVertexCount']=len(sv);report['fixedSkinVertices']=int(data['protectedVertex'][sv].sum())
    report['sourceDetailProtectedMovementP95Mm']=float(np.percentile(data['movementMm'][(data['sourceDetailCurvature']>=report['sourceDetailScalePerMm'])&np.isin(np.arange(len(p)),sv)],95))
    render(s,a,cfg,q,result,data,report)
    assert all(digest(Path(path))==sha for path,sha in hashes.items())
    report['oldInputsHashVerifiedUnchanged']=True
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'index.html').write_text('<meta charset="utf-8"><title>2B transfer variation trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}a{color:skyblue}</style><h1>2B conservative transfer-variation trial</h1><p>Separate postprocess of the saved neutral refit. UV attachments, source profile controls, panty edges and stocking boundary remain fixed. Normal maps unchanged. Movement colors use the same 0–0.25 mm scale throughout.</p><a href="report.json">Measurements</a><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


def render(s,a,cfg,before,after,data,report):
    t=s['triangles'];center=s['position'][t].mean(1);roi=(center[:,1]>790)&(center[:,1]<965)&(abs(center[:,0])<190)&(abs(center[:,2])<135);ids=np.flatnonzero(roi)
    skin=np.zeros(len(t),bool);skin[a['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115])
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);variants=[before,after]
    frames=[material_frames(v,t,s,field,signs)[0] for v in variants];samplers=[MaterialSampler(s,field,f) for f in frames]
    n=[normals(v,t)[t] for v in variants];points=np.concatenate([v[np.unique(t[roi])] for v in variants]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    intensity=np.clip(data['movementMm'][t].mean(1)/report['movementCapMm'],0,1)
    heat=(1-intensity[:,None])*np.array([35,50,76])+intensity[:,None]*np.array([255,216,90])
    for mapped in [True,False]:
        im=Image.new('RGB',(1500,1010),'#18202a');draw=ImageDraw.Draw(im)
        for row,view in enumerate(['back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,title in enumerate(['Current saved refit','Trial / added variation only','Movement / dark 0, yellow 0.25 mm']):
                i=min(col,1)
                def sample(f,bary):return samplers[i].sample(ids[f],bary)
                layer,_,_=raster(variants[i][t[roi]],view,bounds,(500,390),vertex_normals=n[i][roi],normal_sampler=sample if mapped and col<2 else None,face_colors=colors[roi] if col<2 else heat[roi],tight_bounds=True)
                im.paste(layer,(col*500,row*440+38));draw.text((col*500+8,row*440+8),view.title()+' / '+title,font=font,fill='white')
        draw.text((12,888),'Original normal maps ON at unchanged strength.' if mapped else 'Normal maps OFF; fresh smooth geometric normals.',font=font,fill='white')
        draw.text((12,920),f'Max movement {report["maximumMovementMm"]:.4f} mm. UV attachments, clothing and source profile controls unchanged.',font=font,fill='white')
        draw.text((12,952),'Saved neutral 2B result + separate conservative trial; no new reconstruction or refit. Existing meshes retained.',font=font,fill='white')
        im.save(OUT/('comparison-mapped.png' if mapped else 'comparison-geometry.png'))


if __name__=='__main__':main()
