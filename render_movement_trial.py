"""Normal-mapped Cotton movement comparisons, with identical cameras per pose."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from body_motion import load_rig,vertex_weights,deformation_metrics
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from render_density_reduction import reduced_sampler
from inspect_remaining_clips import basis
from reference_surface import unit
from surface_diagnostics import raster


def run(output):
    out=Path(output);report=json.loads((out/'report.json').read_text());model=report['model'];stage=Path(json.loads(Path('static-refit-stage.json').read_text())['folder']);g=stage/'gear'/model
    high=np.load(g/'vanilla-reconstruction.npz');cfg=json.loads((g/'config-original.json').read_text());analysis=json.loads((g/'analysis.json').read_text())
    field=GearNormalField(high,cfg['snapshot'],cfg['assets']);signs=calibration(high,field);rig=load_rig()
    skm=[int(k) for k,v in analysis['materialRoles'].items() if v['role']=='skin'];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    candidates=[('unchanged','Original weights / packed'),('direct-af','Direct AF weights'),('converted','Converted + orientation guard')]
    cases=[dict(id='rest',phase=.5,rotations={})]+[c for c in report['cases'] if c['id'] in ['closed','spread'] and c['phase']==.5]
    for case in cases:
        path=out/(case['id']+'-comparison.png')
        if path.exists():raise FileExistsError(str(path))
        image=Image.new('RGB',(1500,1300),'#18202a');draw=ImageDraw.Draw(image);draw.text((12,8),'Cotton Smalls / '+case['id']+' / original normal maps ON',font=font,fill='white')
        highlight=Image.new('RGB',(1500,520),'#18202a');hd=ImageDraw.Draw(highlight);hd.text((12,8),'Low rear / reversed crotch triangles in red / '+case['id'],font=font,fill='white')
        world=rig.world(case,case['phase'])
        for col,(key,label) in enumerate(candidates):
            d=dict(np.load(out/(key+'.npz')));p=d['position'];t=d['triangles'];q,linear=rig.skin(p,vertex_weights(d),d['boneNames'],world)
            # Shade through original geometric identity across duplicated UV seams.
            _,first,canonical=np.unique(d['sourceHighVertex'],return_index=True,return_inverse=True);nn=normals(q[first],canonical[t])[canonical[t]]
            posed={**d,'position':q,'normal':nn};frames=material_frames(high['position'],high['triangles'],high,field,signs)[0]
            sampler,_=reduced_sampler(posed,high,field,frames,signs)
            color=np.where(np.isin(d['material'],skm)[:,None],[111,173,195],[220,180,115]);m=deformation_metrics(p,q,t,linear);c=p[t].mean(1);region=(abs(c[:,0])<110)&(c[:,1]>790)&(c[:,1]<960);fold=region&(m['signedArea']<=0)
            for row,(name,direction,bounds) in enumerate([('Front',[0,0,1],(-180,180,745,1045)),('Rear',[0,0,-1],(-180,180,745,1045)),('Underside',[0,-1,0],(-170,170,-125,125))]):
                B=basis(direction)
                def normal(face,bary,B=B):return sampler.sample(face,bary)@B
                layer,_,_=raster(q[t]@B,'front',bounds,(500,355),normal_sampler=normal,face_colors=color,tight_bounds=True)
                top=75+400*row;image.paste(layer,(500*col,top));draw.text((500*col+8,top-30),name+' / '+label,font=small,fill='white')
            B=basis([0,-.5,-1]);center=np.array([0.,850.,-49.])@B;bounds=(center[0]-75,center[0]+75,center[1]-62,center[1]+62);colors=color.copy();colors[fold]=[255,70,105]
            def normal(face,bary):return sampler.sample(face,bary)@B
            layer,_,_=raster(q[t]@B,'front',bounds,(500,410),normal_sampler=normal,face_colors=colors,tight_bounds=True);highlight.paste(layer,(col*500,70));hd.text((col*500+8,42),label,font=small,fill='white');hd.text((col*500+8,485),str(int(fold.sum()))+' reversed crotch triangles',font=font,fill='white')
        draw.text((12,1270),'Same AF-density geometry and pose. Only weights change. Controlled skeleton test; live physics has not been simulated.',font=small,fill='white');image.save(path);highlight.save(out/(case['id']+'-reversals.png'));print('Rendered',case['id'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
