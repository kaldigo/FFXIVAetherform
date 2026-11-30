"""Highlight only visible reversed triangles; include the previous 4x control."""
import copy,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from body_motion import load_rig,vertex_weights,deformation_metrics
from reference_surface import unit
from inspect_remaining_clips import basis
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from surface_diagnostics import raster
from garment_analysis import digest

def run():
    root=Path('outputs/cotton-contact-pose-v1/c0201e0289_dwn');old=Path('outputs/ten-shared-join-rerun-v1/c0201e0289_dwn');out=Path('outputs/cotton-reversed-triangles-v1')
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    paths=[root/'run/reconstruction/normal-map-reference.npz',old/'run/reconstruction/normal-map-reference.npz',old/'run/deformation/mesh.npz',root/'run/deformation/mesh.npz'];hashes={str(p):digest(p) for p in paths}
    s=dict(np.load(paths[0]));a=json.loads((root/'run/analysis.json').read_text());skin=np.zeros(len(s['triangles']),bool);skin[a['skinFace']]=True;ns=np.isin(np.arange(len(s['sourcePosition'])),np.unique(s['sourceFace'][skin]))
    native=dict(position=s['sourcePosition'].reshape(-1,3),triangles=np.arange(s['sourcePosition'].size//3).reshape(-1,3),weights=s['sourceWeights'],boneNames=s['boneNames'])
    datasets=[('Original vanilla',native,ns),('Previous vanilla 4x',dict(np.load(paths[1])),skin),('Latest vanilla 4x',s,skin),('Previous AF refit',dict(np.load(paths[2])),skin),('Latest AF refit',dict(np.load(paths[3])),skin)]
    cfg=json.loads((root/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);rig=load_rig();pose=dict(rotations={'j_asi_a_l':[0,0,20.],'j_asi_a_r':[0,0,-20.]});world=rig.world(pose,.5)
    prior=json.loads(Path('outputs/cotton-crotch-detail-v1/report.json').read_text());ref=next(r for r in prior['cases'] if r['pose']=='spread' and r['mesh']=='Latest AF refit');ids=np.array(ref['foldFaces']);parents=s['sourceFace'][ids];bc=s['sourceBarycentric'][ids].mean(1)
    im=Image.new('RGB',(2250,1000),'#18202a');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17);draw.text((12,8),'Spread legs / reversed crotch triangles highlighted red / original normal maps ON',font=font,fill='white');rows=[]
    for col,(label,d,sk) in enumerate(datasets):
        p=d['position'];t=d['triangles'];q,blend=rig.skin(p,vertex_weights(d),d['boneNames'],world);met=deformation_metrics(p,q,t,blend);c=p[t].mean(1);region=(abs(c[:,0])<110)&(c[:,1]>790)&(c[:,1]<960);folds=np.flatnonzero(region&(met['signedArea']<=0));colors=np.where(sk[:,None],[111,173,195],[220,180,115]);colors[folds]=[255,70,105]
        if col==0:
            sampler=copy.copy(field);B=blend.reshape(-1,3,3,3)
            for k in ['n','t','b']:setattr(sampler,k,unit(np.einsum('fcij,fcj->fci',B,getattr(field,k))))
            marks=np.einsum('ni,nij->nj',bc,q[t[parents]])
        else:
            sampler=MaterialSampler(s,field,material_frames(q,t,s,field,signs)[0]);marks=q[t[ids]].mean(1)
        rowreport=dict(mesh=label,foldFaces=folds.tolist(),sourceFaces=(folds if col==0 else s['sourceFace'][folds]).tolist(),visible={})
        for row,(view,direction) in enumerate([('Low rear',[0,-.5,-1]),('Under / rear',[0,-1,-.35])]):
            B=basis(direction);center=marks.mean(0)@B;bounds=(center[0]-52,center[0]+52,center[1]-40,center[1]+40)
            def sample(f,b,sampler=sampler,B=B):return sampler.sample(f,b)@B
            layer,pix,_=raster(q[t]@B,'front',bounds,(450,360),normal_sampler=sample,face_colors=colors,tight_bounds=True);top=82+420*row;im.paste(layer,(450*col,top));draw.text((450*col+8,top-30),view+' / '+label,font=small,fill='white')
            visible=np.unique(pix[pix>=0]);rowreport['visible'][view]=np.intersect1d(visible,folds).tolist();scale=min(450/104,360/80)
            for side in [marks[:,0]<0,marks[:,0]>0]:
                m=marks[side].mean(0)@B;x=450*col+225+(m[0]-center[0])*scale;y=top+180-(m[1]-center[1])*scale
                draw.ellipse((x-21,y-21,x+21,y+21),outline='#6bdce9' if len(folds) else '#929ca6',width=2)
        draw.text((450*col+8,940),str(len(folds))+' reversed crotch triangles',font=small,fill='white');rows.append(rowreport)
    draw.text((12,975),'Three triangles per side on latest meshes. Grey circles mark corresponding locations on controls. Full garment retained for occlusion.',font=small,fill='white');im.save(out/'highlighted-comparison.png');assert hashes=={str(p):digest(p) for p in paths}
    (out/'report.json').write_text(json.dumps(dict(pose=pose,cases=rows,inputHashes=hashes,scope='Same controlled spread pose and original retained weights. Reversal measured against the carried rest orientation. No mesh or movement repair performed.'),indent=2)+'\n')
    print([(r['mesh'],len(r['foldFaces'])) for r in rows])

if __name__=='__main__':run()
