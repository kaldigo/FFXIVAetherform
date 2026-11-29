"""Current-only source/reconstruction/refit close-ups of named review regions."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reconstruct_gear_normals import GearNormalField
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for


def run(folder,name,low,high,views):
    folder=Path(folder);out=folder/(name+'-closeup.png')
    if out.exists():return
    root=folder/'run';s=np.load(root/'reconstruction/normal-map-reference.npz');t=s['triangles'];linear=np.load(root/'prepared/control.npz')['position'];center=linear[t].mean(1);selected=np.all(center>=low,axis=1)&np.all(center<=high,axis=1);ids=np.flatnonzero(selected);assert len(ids);cfg=json.loads((folder/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);result=json.loads((folder/'result.json').read_text());fitted=np.load(result['finalMesh'])['position'];a=json.loads((root/'analysis.json').read_text());skin=np.zeros(len(t),bool);skin[a['skinFace']]=1;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);cols=[('Original + normals',linear),('Current reconstruction',s['position']),('Current AF refit',fitted)];image=Image.new('RGB',(1500,len(views)*440+70),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);points=np.concatenate([q[np.unique(t[selected])] for _,q in cols])
    for row,view in enumerate(views):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(title,q) in enumerate(cols):
            def sample(f,b):
                f=ids[f];return field.sample(s['sourceFace'][f],np.einsum('ni,nij->nj',b,s['sourceBarycentric'][f]))
            im,_,_=raster(q[t[selected]],view,bounds,(500,390),vertex_normals=normals(q,t)[t[selected]],normal_sampler=sample if col==0 else None,face_colors=colors[selected],tight_bounds=True);image.paste(im,(col*500,row*440+38));draw.text((col*500+8,row*440+8),view.title()+' / '+title,font=font,fill='white')
    draw.text((12,len(views)*440+10),name+' / current batch only / matched cameras and lights; fresh geometry normals on reconstructed/refit columns.',font=font,fill='white');image.save(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');p.add_argument('--name',required=True);p.add_argument('--low',nargs=3,type=float,required=True);p.add_argument('--high',nargs=3,type=float,required=True);p.add_argument('--views',nargs='+',default=['front','back']);a=p.parse_args();run(a.folder,a.name,np.array(a.low),np.array(a.high),a.views)
