"""Review original, Small, Medium and Large in common cameras and lighting."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames,MaterialSampler
from reference_surface import unit
from surface_diagnostics import raster
from review_garment_batch import bounds_for


def run(base,root):
    base=Path(base);root=Path(root);out=root/'review';out.mkdir(exist_ok=False);model='c0201e0485_top'
    cfg=json.loads((base/'new'/model/'config.json').read_text());g=base/'new'/model/'geometry'
    source=dict(np.load(g/'prepared/source-reference.npz'));high=dict(np.load(g/'reconstruction/normal-map-reference.npz'))
    component=np.load(base/'review/components.npz');visible=component['visible'];regions=component['labels'];hv=visible[high['sourceFace']]
    field=GearNormalField(source,cfg['snapshot'],cfg['assets']);signs=calibration(source,field)
    datasets=[('Original vanilla',source['sourcePosition'],field.sample,visible)]
    rows=[]
    for name,case in [('Small',base),('Medium',root/'medium'),('Large',root/'large')]:
        folder=case/'new'/model;result=json.loads((folder/'result.json').read_text());mesh=dict(np.load(result['finalHighMesh']))
        h=dict(np.load(folder/'geometry/reconstruction/normal-map-reference.npz'));np.testing.assert_array_equal(h['sourceFace'],high['sourceFace']);np.testing.assert_allclose(h['position'],high['position'],atol=0,rtol=0)
        frames,_=material_frames(mesh['position'],mesh['triangles'],h,field,signs);sampler=MaterialSampler(h,field,frames)
        datasets.append((name,mesh['position'][mesh['triangles']],sampler.sample,hv))
        measurements=json.loads((case/'review/flower-measurements.json').read_text());row=dict(size=name,flowers=[])
        for d in measurements['details']:
            af=d['stages']['AF'];row['flowers'].append(dict(component=d['component'],medianClothGapMm=af['gapToClothMm']['median'],minimumSignedGapMm=af['signedGapMm']['minimum'],edgeChangePct=af['edgeLengthChangePct'],shape=af['shape']))
        row['spacing']=measurements['centreSpacing']['AF'];rows.append(row)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    full=Image.new('RGB',(1800,1230),'#18202a');draw=ImageDraw.Draw(full);points=np.concatenate([p[v].reshape(-1,3) for _,p,_,v in datasets])
    skin=lambda mat:np.where((mat==0)[:,None],[111,173,195],[220,180,115])
    for col,(name,tri,sample,vis) in enumerate(datasets):
        ids=np.flatnonzero(vis);mat=source['sourceMaterial'] if col==0 else source['sourceMaterial'][high['sourceFace']]
        for row,view in enumerate(['front','back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            picture,_,_=raster(tri[ids],view,bounds,(450,340),normal_sampler=lambda f,b,_s=sample,_ids=ids:_s(_ids[f],b),face_colors=skin(mat)[ids],tight_bounds=True)
            full.paste(picture,(450*col,45+375*row));draw.text((450*col+8,12+375*row),view.title()+' / '+name,font=font,fill='white')
    draw.text((12,1155),'Faire Joi / original normal maps ON / identical source reconstruction in all three sizes',font=font,fill='white')
    draw.text((12,1183),'Medium/Large: native size morph plus retained Small fitting cleanup. Legs unchanged.',font=font,fill='white')
    draw.text((12,1208),'Diagnostic only: source construction/support input absent in all cases. No movement test.',font=font,fill='white');full.save(out/'full-comparison.png')
    # Match the same local camera across all sizes. The flower labels only select
    # the diagnostic framing; they are never supplied as solver constraints.
    selected=np.isin(regions,[773,775,774]);hp=np.isin(regions[high['sourceFace']],[773,775,774])
    detail_points=np.concatenate([tri[selected if i==0 else hp].reshape(-1,3) for i,(_,tri,_,_) in enumerate(datasets)])
    lo=detail_points.min(0);hi=detail_points.max(0);bounds=(lo[0]-22,hi[0]+22,lo[1]-20,hi[1]+20)
    detail=Image.new('RGB',(2400,850),'#18202a');d=ImageDraw.Draw(detail)
    for col,(name,tri,sample,vis) in enumerate(datasets):
        ids=np.flatnonzero(vis);picture,_,_=raster(tri[ids],'front',bounds,(600,735),normal_sampler=lambda f,b,_s=sample,_ids=ids:_s(_ids[f],b),face_colors=np.tile([220,180,115],(len(ids),1)),tight_bounds=True)
        detail.paste(picture,(600*col,45));d.text((600*col+12,10),name,font=font,fill='white')
    d.text((12,790),'Faire Joi / flower detail / same camera, scale, light and normal-map strength',font=font,fill='white')
    d.text((12,820),'Diagnostic: construction/support input missing; Medium/Large cleanup inherited from Small.',font=font,fill='white');detail.save(out/'flowers-comparison.png')
    report=dict(sizes=rows,reconstructionBitIdentical=True,legsUnchanged=True,constructionInputAvailable=False,movementTested=False)
    (out/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Faire Joi size comparison</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>Fresh Faire Joi: Small / Medium / Large</h1><p>Original normal maps ON. Shared source and analysis, changed AF size only. Diagnostic omits unavailable source construction/support inputs. Medium/Large fitting envelopes inherit Small cleanup by native preset displacement; movement untested.</p><img src="flowers-comparison.png"><img src="full-comparison.png">')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',default='outputs/faire-joi-fresh-v1');p.add_argument('--root',default='outputs/faire-joi-sizes-v1');a=p.parse_args();run(a.base,a.root)
