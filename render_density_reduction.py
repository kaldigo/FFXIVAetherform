"""Depth-tested high/AF-density comparisons with original normal maps and wireframes."""
import argparse,html,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reference_surface import unit
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import uv_derivatives,rebuilt_frames,MaterialSampler
from review_garment_batch import bounds_for
from render_af_comparison import camera
from surface_diagnostics import raster
from garment_analysis import digest

def reduced_sampler(low,high,field,high_frames,signs):
    p=low['position'];t=low['triangles'];uv=low['shadingSourceUv'];n=low['normal'];material=low['material'];_,_,_,valid=uv_derivatives(p[t],uv)
    tt=np.zeros_like(n);bb=np.zeros_like(n)
    if valid.any():_,tt[valid],bb[valid]=rebuilt_frames(p,t[valid],uv[valid],material[valid],signs,n[valid])
    if (~valid).any():
        ids=np.flatnonzero(~valid);corner=low['sourceHighCorner'][t[ids]];old=high_frames[0].reshape(-1,3)[corner];t0=high_frames[1].reshape(-1,3)[corner];b0=high_frames[2].reshape(-1,3)[corner];target=n[ids]
        v=np.cross(old,target);cos=np.sum(old*target,axis=2);transport=t0+np.cross(v,t0)+np.cross(v,np.cross(v,t0))/np.maximum(1+cos,1e-10)[:,:,None]
        opposite=cos<-.999999
        if opposite.any():
            axis=unit(np.cross(old[opposite],np.eye(3)[np.argmin(abs(old[opposite]),axis=1)]));transport[opposite]=2*axis*np.sum(axis*t0[opposite],axis=1)[:,None]-t0[opposite]
        tt[ids]=unit(transport-target*np.sum(transport*target,axis=2)[:,:,None]);hand=np.where(np.sum(np.cross(old,t0)*b0,axis=2)>=0,1.,-1.);bb[ids]=unit(np.cross(target,tt[ids]))*hand[:,:,None]
    fake=dict(uv=uv,sourceMaterial=material,sourceFace=np.arange(len(t)))
    return MaterialSampler(fake,field,(n,tt,bb)),int((~valid).sum())

def wireframe(image,p,view,bounds,pixels,bary):
    h,v,*_=camera(view);scale=min(image.width/(bounds[1]-bounds[0]),image.height/(bounds[3]-bounds[2]));xy=p[:,:,[h,v]]*scale
    edges=np.stack([xy[:,1]-xy[:,2],xy[:,2]-xy[:,0],xy[:,0]-xy[:,1]],axis=1);a=xy[:,1]-xy[:,0];b=xy[:,2]-xy[:,0];area=abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]);height=area[:,None]/np.maximum(np.linalg.norm(edges,axis=2),1e-12)
    selected=pixels>=0;mask=np.zeros(pixels.shape,bool);mask[selected]=(bary[selected]*height[pixels[selected]]).min(1)<.45
    rgb=np.array(image);rgb[mask]=(rgb[mask]*.20).astype(np.uint8);return Image.fromarray(rgb)

def render(root,model):
    root=Path(root);manifest=json.loads((root/'cases.json').read_text());case=next(c for c in manifest['cases'] if c['model']==model);out=root/model
    if (out/'comparison.png').exists():raise FileExistsError('Review image already exists')
    folder=Path(manifest['checkpoint'])/'gear'/model;high=dict(np.load(folder/'vanilla-reconstruction.npz'));mesh=dict(np.load(folder/'af-refit.npz'));low=dict(np.load(out/'mesh.npz'));cfg=json.loads((folder/'config-original.json').read_text());analysis=json.loads((folder/'analysis.json').read_text());report=json.loads((out/'report.json').read_text())
    field=GearNormalField(high,cfg['snapshot'],cfg['assets']);signs=calibration(high,field);frames=material_frames(mesh['position'],mesh['triangles'],high,field,signs)[0];high_sample=MaterialSampler(high,field,frames);low_sample,fallback=reduced_sampler(low,high,field,frames,signs)
    hmat=high['sourceMaterial'][high['sourceFace']];lmat=low['material'];skinm={int(k) for k,v in analysis['materialRoles'].items() if v['role']=='skin'};hc=np.array([[111,173,195] if int(m) in skinm else [220,180,115] for m in hmat]);lc=np.array([[111,173,195] if int(m) in skinm else [220,180,115] for m in lmat])
    width,height=430,320;image=Image.new('RGB',(width*4,1180),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    points=mesh['position'];red=report['reduction'];draw.text((10,6),case['name']+' / fitted shape retained; original normal maps ON',font=font,fill='white')
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(label,d,sampler,colors) in enumerate([('High resolution',mesh,high_sample,hc),('AF density',low,low_sample,lc)]):
            layer,pix,bc=raster(d['position'][d['triangles']],view,bounds,(width,height),normal_sampler=sampler.sample,face_colors=colors,tight_bounds=True);top=65+350*row;image.paste(layer,(col*width,top));image.paste(wireframe(layer,d['position'][d['triangles']],view,bounds,pix,bc),((col+2)*width,top))
            for offset,title in [(col,label),(col+2,label+' / wire')]:draw.text((offset*width+8,top-25),view.title()+' / '+title,font=small,fill='white')
    audit=report['audit'];draw.text((10,1123),'Triangles: {:,} → {:,} ({:.1f}% removed). Measured AF density: {:.3f}x.'.format(red['highTriangles'],red['reducedTriangles'],100*red['triangleReductionFraction'],red['measuredAFDensityFactor']),font=font,fill='white');draw.text((10,1152),'Sampled high→low deviation: p95 {:.3f} mm; max {:.3f} mm. UVs and weights retained at kept vertices.'.format(audit['highToReducedMm']['p95'],audit['highToReducedMm']['maximum']),font=small,fill='white');image.save(out/'comparison.png')
    (out/'render-report.json').write_text(json.dumps(dict(originalNormalMapsApplied=True,normalMapStrengths=field.strength,reducedCollapsedUvFallbackFaces=fallback,wireframe='Actual visible triangle edges; depth-tested full outfit.',inputHashes={str(p):digest(p) for p in [out/'mesh.npz',folder/'af-refit.npz',folder/'vanilla-reconstruction.npz']},scope='Same cameras, scale, diagnostic light, source normal maps and strengths. Retained source skin UVs used for comparable source-normal shading; final AF UVs remain in the exported mesh. No physics or animation test.'),indent=2)+'\n')
    print(case['name'],'rendered',flush=True)

def gallery(root):
    root=Path(root);m=json.loads((root/'cases.json').read_text());cards=[];rows=[]
    for c in m['cases']:
        p=root/c['model']/'report.json';r=json.loads(p.read_text()) if p.exists() else dict(status='pending');rows.append({**dict(model=c['model'],name=c['name']),**r});image=root/c['model']/'comparison.png'
        cards.append('<section><h2>'+html.escape(c['name'])+'</h2><p>'+html.escape(r['status'])+'</p>'+('<a href="'+c['model']+'/comparison.png"><img src="'+c['model']+'/comparison.png"></a>' if image.exists() else '')+'</section>')
    (root/'batch-report.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>AF-density reduction</title><style>body{background:#18202a;color:#eef2f6;font:17px system-ui;max-width:1750px;margin:auto;padding:24px}img{width:100%}section{border-top:1px solid #536579;margin:25px 0}</style><h1>AF-density fitted garment comparison</h1><p>High-resolution fit / AF-density fit / high wireframe / reduced wireframe. Original normal maps and unchanged strengths throughout. Static shape review; movement data conversion remains a later stage.</p>'+''.join(cards),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--only',nargs='*');p.add_argument('--gallery',action='store_true');a=p.parse_args()
    if a.gallery:gallery(a.output)
    else:
        m=json.loads((Path(a.output)/'cases.json').read_text())
        for c in m['cases']:
            if not a.only or c['model'] in a.only:render(a.output,c['model'])
