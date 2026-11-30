"""Render an isolated fresh-source trial, including native variant visibility."""
import argparse,json,re
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reference_surface import unit
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames,MaterialSampler
from render_density_reduction import reduced_sampler
from review_garment_batch import bounds_for
from surface_diagnostics import raster


def run(root,model):
    root=Path(root);case=root/'new'/model;g=case/'geometry'
    cfg=json.loads((case/'config.json').read_text());result=json.loads((case/'result.json').read_text())
    receipt=json.loads((root/'vanilla/receipt.json').read_text())
    snap=json.loads(Path(cfg['snapshot']).read_text())
    source=dict(np.load(g/'prepared/source-reference.npz'));high=dict(np.load(g/'reconstruction/normal-map-reference.npz'))
    fitted=dict(np.load(result['finalHighMesh']));low=dict(np.load(result['staticMesh']))
    analysis=json.loads((g/'analysis.json').read_text());field=GearNormalField(source,cfg['snapshot'],cfg['assets']);signs=calibration(source,field)
    native=dict(position=source['sourcePosition'].reshape(-1,3),triangles=np.arange(source['sourcePosition'].size//3).reshape(-1,3))
    samplers=[]
    for mesh in (high,fitted):
        frames,_=material_frames(mesh['position'],mesh['triangles'],high,field,signs)
        mesh['normal']=frames[0]
        samplers.append(MaterialSampler(high,field,frames).sample)
    frames=tuple(unit(np.einsum('fci,fij->fcj',high['sourceBarycentric'],getattr(field,k)[high['sourceFace']])) for k in ['n','t','b'])
    low_sampler,_=reduced_sampler(low,high,field,frames,signs)
    # IMC controls the atr_tv_* variant attributes. Body slot attributes remain
    # enabled for this standalone, unoccluded top comparison.
    mask=receipt['imcVariant']['AttributeMask'];visible=[]
    for mesh in snap['levels'][0]['meshes']:
        active=np.ones(mesh['indexCount']//3,bool)
        for sub in snap['tables']['SubMeshes'][mesh['subMeshStart']:mesh['subMeshStart']+mesh['subMeshCount']]:
            required=sub['AttributeIndexMask'];enabled=True
            for bit,name in enumerate(snap['tables']['Attributes']):
                match=re.fullmatch('atr_tv_([a-j])',name)
                if match and required&(1<<bit) and not mask&(1<<(ord(match[1])-ord('a'))):enabled=False
            start=(sub['IndexOffset']-mesh['startIndex'])//3
            if not enabled:active[start:start+sub['IndexCount']//3]=False
        visible.extend(active)
    visible=np.asarray(visible);hv=visible[high['sourceFace']]
    corner_faces=low['sourceHighCorner'][low['triangles']]//3
    lv=hv[corner_faces];mixed=np.any(lv!=lv[:,:1],axis=1)
    native_material=source['sourceMaterial'];hm=native_material[high['sourceFace']]
    datasets=[('Original vanilla',native,field.sample,native_material,visible),
              ('Reconstruction',high,samplers[0],hm,hv),
              ('AF transfer',fitted,samplers[1],hm,hv),
              ('AF reduced',low,low_sampler.sample,low['material'],lv.sum(1)>=2)]
    out=root/'review';out.mkdir(exist_ok=True)
    from garment_topology import weld_garment
    from transfer_support_analysis import components
    native_points,native_triangles=weld_garment(source)
    cloth=np.array([analysis['materialRoles'][str(int(mid))]['role']!='skin' for mid in source['sourceMaterial']])
    component_labels,component_records=components(native_points,native_triangles,cloth&visible)
    np.savez_compressed(out/'components.npz',labels=component_labels,visible=visible)
    (out/'components.json').write_text(json.dumps(component_records,indent=2)+'\n')
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
    points=np.concatenate([m['position'][m['triangles'][v]].reshape(-1,3) for _,m,_,_,v in datasets])
    for mapped in (True,False):
        image=Image.new('RGB',(1800,1230),'#18202a');draw=ImageDraw.Draw(image)
        for col,(label,mesh,sampler,materials,shown) in enumerate(datasets):
            ids=np.flatnonzero(shown)
            skin=np.array([analysis['materialRoles'][str(int(x))]['role']=='skin' for x in materials])
            colors=np.where(skin[:,None],[111,173,195],[220,180,115])[ids]
            sample=lambda faces,bary,_s=sampler,_ids=ids:_s(_ids[faces],bary)
            for row,view in enumerate(['front','back','side']):
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                picture,_,_=raster(mesh['position'][mesh['triangles'][ids]],view,bounds,(450,340),normal_sampler=sample if mapped else None,vertex_normals=None if mapped or label=='Original vanilla' else mesh['normal'][ids],face_colors=colors,tight_bounds=True)
                image.paste(picture,(450*col,45+375*row));draw.text((450*col+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
        draw.text((10,1155),'Faire Joi / '+('original normal maps ON, unchanged strengths' if mapped else 'geometry only; no texture normal map'),font=font,fill='white')
        draw.text((10,1182),'Diagnostic only: fresh local analysis; precompiled construction/support input unavailable.',font=font,fill='white')
        draw.text((10,1207),'Variant visibility applied for rendering; the solver retained the complete native model.',font=font,fill='white')
        image.save(out/('comparison-mapped.png' if mapped else 'comparison-geometry.png'))
    report=dict(item=receipt['item'],sourceHash=receipt['sha256'],materialVariant=receipt['imcVariant']['MaterialId'],
                staticDiagnosticSeconds=result['staticWallSeconds'],completePipeline=False,movementTested=False,
                missingStage='Precompiled source construction/support routing',previousRefitUsed=False,
                nativeTriangles=len(visible),visibleNativeTriangles=int(visible.sum()),reconstructedTriangles=len(hv),
                reducedTriangles=len(low['triangles']),reducedTrianglesCrossingVariantVisibility=int(mixed.sum()),
                reductionAudit=result['reductionAudit'],warnings=json.loads((g/'run.json').read_text())['warnings'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Fresh Faire Joi diagnostic</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>Faire Joi: fresh-source diagnostic</h1><p>Incomplete construction inputs: support routing was not run. No prior refit reused. Variant visibility is a render filter; complete native geometry participated in the solver.</p><img src="comparison-mapped.png"><img src="comparison-geometry.png">')
    print(json.dumps({k:v for k,v in report.items() if k not in ('warnings','reductionAudit')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--model',required=True);a=p.parse_args();run(a.root,a.model)
