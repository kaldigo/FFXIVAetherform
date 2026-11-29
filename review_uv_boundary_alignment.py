"""Zoomed UV boundary overlays: original AF versus registered correspondence."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import align_uv_boundaries as u

def run():
    out=u.OUT;af=np.load(u.h.AF);aligned=np.load(out/'aligned-uv.npz')['alignedUv'];data=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz');donor=np.load(out/'registered-donors.npz')
    models={};refs={}
    for slot in ['top','legs']:
        fs=np.flatnonzero(af['group']==slot);a=u.topology(af['sourcePosition'],af['uv'][fs],af['triangles'][fs]);models[slot]=(a,aligned[fs])
        refs[slot]=u.topology(data['stock_'+slot+'_p'],data['stock_'+slot+'_uv'])
    refs['lunar_top']=u.topology(data['lunar_top_p'],donor['lunar_top_uv'])
    views=[('Shoulder / main chart','top','top',(.675,.698,.145,.165)),('Rear waist / right chart','legs','legs',(.737,.772,.388,.447)),
        ('Inner thigh / left chart','legs','legs',(.486,.501,.527,.563)),('Chest centre / donor-only interval','top','lunar_top',(.531,.544,.180,.207))]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    im=Image.new('RGB',(1400,1740),'#18202a');draw=ImageDraw.Draw(im)
    for row,(label,slot,refkey,bounds) in enumerate(views):
        a,new=models[slot];ref=refs[refkey]
        for col,(title,uv,color) in enumerate([('Before alignment',a['uv'],'#6edbff'),('Aligned correspondence',new,'#7fe5ad')]):
            layer=Image.new('RGB',(680,350),'#18202a');d=ImageDraw.Draw(layer);x0,x1,y0,y1=bounds;scale=min(620/(x1-x0),300/(y1-y0))
            def xy(q):return 340+(q[0]-(x0+x1)/2)*scale,175+(q[1]-(y0+y1)/2)*scale
            for axis in [0,1]:
                low,high=(x0,x1) if axis==0 else (y0,y1)
                for value in np.arange(np.floor(low/.005)*.005,high+.001,.005):
                    if axis==0:d.line([xy([value,y0]),xy([value,y1])],fill='#30434f')
                    else:d.line([xy([x0,value]),xy([x1,value])],fill='#30434f')
            for edge,left,right in ref['seam']:
                for f,i,j in [left,right]:d.line([xy(q)for q in ref['uv'][f,[i,j]]],fill='#efad68',width=5)
            for edge,left,right in a['seam']:
                for f,i,j in [left,right]:d.line([xy(q)for q in uv[f,[i,j]]],fill=color,width=2)
            if row==0:
                # The shoulder's curve already looked similar; its shared
                # three-chart junction was displaced ALONG that curve.
                hits=np.where(a['t']==726);original_points=a['uv'][hits];aligned_points=new[hits]
                pick=np.flatnonzero((original_points[:,0]>x0)&(original_points[:,0]<x1)&(original_points[:,1]>y0)&(original_points[:,1]<y1))[0]
                refpoint=aligned_points[pick];shown=original_points[pick] if col==0 else refpoint
                rx,ry=xy(refpoint);sx,sy=xy(shown)
                d.ellipse((rx-7,ry-7,rx+7,ry+7),outline='#efad68',width=3)
                d.ellipse((sx-4,sy-4,sx+4,sy+4),fill=color)
                d.line((sx,sy,sx+35,sy-65),fill=color,width=1);d.text((sx+10,sy-90),'AF junction' if col==0 else 'Aligned junction',font=small,fill=color)
                if col==0:d.text((rx-130,ry+18),'Vanilla junction',font=small,fill='#efad68')
            d.rectangle((10,10,670,340),outline='#58717f',width=1)
            im.paste(layer,(col*700+10,row*415+50));draw.text((col*700+15,row*415+12),label+' / '+title,font=font,fill='white')
            draw.text((col*700+20,row*415+393),'U '+format(x0,'.3f')+'-'+format(x1,'.3f')+'   V '+format(y0,'.3f')+'-'+format(y1,'.3f'),font=small,fill='#b9cbd3')
    draw.text((15,1670),'Orange: paired vanilla boundary   Cyan: original AF UV   Green: corrected AF correspondence UV',font=font,fill='white')
    draw.text((15,1703),'Only correspondence coordinates change. AF model UVs, topology and accepted meshes remain unchanged.',font=font,fill='white')
    im.save(out/'boundary-alignment-comparison.png')

if __name__=='__main__':run()
