"""Separate normal-texture displacement from shoulder scaffold and sample aliasing."""
import json,contextlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reconstruct_gear_normals import GearNormalField
from reconstruct_normal_map import integrate_height
from reference_surface import unit,areas
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for

BASE=Path('outputs/ao-dai-cloth-interiors-v2/run')
OUT=Path('outputs/ao-dai-shoulder-normal-probes-v1')


def run():
    if OUT.exists():raise ValueError('Use a new output directory')
    OUT.mkdir(parents=True);s=np.load(BASE/'reconstruction/normal-map-reference.npz');a=json.loads((BASE/'analysis.json').read_text());cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);reg=np.load(BASE/'construction-analysis/construction-controls.npz')['sourceRegion'];base=s['authoredCurveBaseline'];tt=s['triangles'];center=base[tt].mean(1);selected=(reg==5)&(center[:,1]>1280)&(abs(center[:,0])<230);faces=np.flatnonzero(selected);verts,inverse=np.unique(tt[selected],return_inverse=True);t=inverse.reshape(-1,3);v=base[verts];parent=s['sourceFace'][selected];bary=s['sourceBarycentric'][selected];authored=field.sample(np.repeat(parent,3),bary.reshape(-1,3),False).reshape(-1,3,3);direction=np.zeros_like(v)
    for k in range(3):np.add.at(direction,t[:,k],authored[:,k]*areas(v[t])[:,None])
    direction=unit(direction);fixed=np.flatnonzero(np.isin(verts,a['reconstructionProtectedVertices']));centroid=s['normalMapTarget'][selected];no_texture=field.sample(parent,bary.mean(1),False)
    cells=np.eye(3)[None]
    for _ in range(2):
        x,y,z=cells[:,0],cells[:,1],cells[:,2];xy=(x+y)/2;yz=(y+z)/2;zx=(z+x)/2;cells=np.concatenate([np.stack([x,xy,zx],1),np.stack([xy,y,yz],1),np.stack([zx,yz,z],1),np.stack([xy,yz,zx],1)])
    locations=cells.mean(1);samples=field.sample(np.repeat(parent,16),np.einsum('ci,fij->fcj',locations,bary).reshape(-1,3)).reshape(-1,16,3);mean=unit(samples.mean(1));variation=np.degrees(np.arccos(np.clip(np.sum(samples*mean[:,None],axis=2),-1,1))).max(1)
    probes={};report=dict(normalVariationP95Degrees=float(np.percentile(variation,95)),trianglesOver20Degrees=int((variation>20).sum()),triangles=len(t),peaks={},probes={})
    for name,target in [('centroid-normal',centroid),('no-texture',no_texture),('16-sample-normal',mean)]:
        with (OUT/(name+'.log')).open('w') as log,contextlib.redirect_stdout(log):q=integrate_height(v,t,target,np.ones(len(t),bool),direction,.0001,fixed_vertices=fixed)
        probes[name]=q;report['probes'][name]={}
        for g in [10481,13474,4829,7991]:
            i=int(np.flatnonzero(verts==g)[0]);report['probes'][name][str(g)]=dict(movementFromScaffoldMm=float(np.linalg.norm(q[i]-v[i])),verticalMoveMm=float(q[i,1]-v[i,1]),currentReplayErrorMm=float(np.linalg.norm(q[i]-s['position'][g])))
        print(name,report['probes'][name],flush=True)
    np.savez_compressed(OUT/'probes.npz',vertex=verts,triangles=t,baseline=v,current=s['position'][verts],maximumWithinFaceNormalVariationDegrees=variation,**probes);(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    render()


def render():
    data=np.load(OUT/'probes.npz');t=data['triangles'];columns=[('Current full reconstruction',data['current']),('Local centroid replay',data['centroid-normal']),('Texture disabled',data['no-texture']),('16 samples per triangle',data['16-sample-normal'])];image=Image.new('RGB',(4*500,430),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19);bounds=bounds_for(np.concatenate([q for _,q in columns]),'front')
    for col,(label,q) in enumerate(columns):
        layer,_,_=raster(q[t],'front',bounds,(500,300),vertex_normals=normals(q,t)[t],tight_bounds=True);image.paste(layer,(col*500,40));draw.text((col*500+8,8),label,font=font,fill='white')
    draw.text((12,350),'Diagnostic upper-main-cloth subproblem. Boundaries and analyzed controls fixed; current refit unchanged.',font=font,fill='white');draw.text((12,383),'No-texture and 16-sample tests change target normal evidence only. Recomputed geometry normals in all columns.',font=font,fill='white');image.save(OUT/'shoulder-normal-probes.png')


if __name__=='__main__':run()
