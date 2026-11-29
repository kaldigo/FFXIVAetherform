"""Matched-location error maps and a close-up of the original folded triangle."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import build_hybrid_uv_map as h

OUT=Path('outputs/hybrid-uv-map-v2')

def run():
    a=np.load(OUT/'mapping.npz');d=np.load(OUT/'diagnostics.npz');old=np.load('outputs/hybrid-uv-map-v1/mapping.npz')
    v=a['afPosition'];t=a['triangles'];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    witness=d['afFace'][d['reliableNativeUv']];errors=[d['previousErrorMm'][d['reliableNativeUv']],d['revisedErrorMm'][d['reliableNativeUv']]]
    knots=[0,.5,1,3,6,10];palette=np.array([[85,175,181],[112,206,163],[228,213,112],[238,156,89],[219,87,92],[192,78,169]])
    im=Image.new('RGB',(1400,1420),'#18202a');draw=ImageDraw.Draw(im)
    views=[('front',(-145,145,1120,1350),'Chest'),('front',(-150,150,790,1010),'Pelvis / front'),('back',(-150,150,790,1010),'Pelvis / rear')]
    for col,(label,error) in enumerate(zip(['Previous mapping','Revised mapping'],errors)):
        color=np.tile([75,87,98],(len(t),1));color[witness]=np.stack([np.interp(error,knots,palette[:,j]) for j in range(3)],axis=1)
        for row,(view,bounds,region) in enumerate(views):
            layer,_,_=h.raster(v[t],view,bounds,(700,400),vertex_normals=h.safe_normals(v,t)[t],face_colors=color)
            im.paste(layer,(col*700,row*450+45));draw.text((col*700+15,row*450+10),region+' / '+label,font=font,fill='white')
    draw.text((15,1355),'Both error maps use unchanged AF geometry for location. Grey: no retained native UV reference.',font=font,fill='white')
    draw.text((15,1385),'Teal: <0.5 mm   Green/yellow: 0.5-1 mm   Orange: 1-3 mm   Red/purple: >3 mm',font=font,fill='white');im.save(OUT/'outlier-error-map.png')
    f=18201;ix=t[f];patch=np.isin(t,ix).any(1)
    for _ in range(2):patch|=np.isin(t,np.unique(t[patch])).any(1)
    patches=t[patch];im=Image.new('RGB',(1400,1090),'#18202a');draw=ImageDraw.Draw(im);metrics={}
    for col,(label,p) in enumerate([('Previous / reversed triangle',old['mappedPosition']),('Revised / surface constrained',a['mappedPosition'])]):
        q=p[ix];cross=np.cross(q[1]-q[0],q[2]-q[0]);long=max(np.linalg.norm(q[i]-q[j]) for i,j in [(0,1),(1,2),(2,0)])
        metrics[label]=dict(areaMm2=float(np.linalg.norm(cross)/2),minimumAltitudeMm=float(np.linalg.norm(cross)/long))
        for row,(axes,bounds,name) in enumerate([([0,2],(5,27,15,51),'Underside / X-Z'),([2,1],(15,51,845,870),'Side projection / Z-Y')]):
            x0,x1,y0,y1=bounds;scale=min(620/(x1-x0),390/(y1-y0));left=col*700;top=row*490+55
            panel=Image.new('RGB',(700,430),'#18202a');pd=ImageDraw.Draw(panel)
            def xy(point):return 350+(point[axes[0]]-(x0+x1)/2)*scale,200-(point[axes[1]]-(y0+y1)/2)*scale
            for tri in p[patches]:pd.line([xy(q) for q in tri]+[xy(tri[0])],fill='#506c79',width=1)
            pd.polygon([xy(q) for q in p[ix]],fill='#a44158' if col==0 else '#317c67')
            pd.line([xy(q) for q in p[ix]]+[xy(p[ix[0]])],fill='#ff8b9a' if col==0 else '#7ce8ba',width=3)
            for i in ix:
                x,y=xy(p[i]);color='#72d8ff' if i==7768 else '#ffc477';pd.ellipse((x-5,y-5,x+5,y+5),fill=color)
                dx,dy={7768:(-80,8),7779:(15,-36),7769:(-85,-36)}[int(i)]
                pd.line((x,y,x+dx+(60 if dx<0 else 0),y+dy+20),fill=color,width=1);pd.text((x+dx,y+dy),str(i),font=font,fill=color)
            im.paste(panel,(left,top))
            draw.text((left+15,row*490+10),label+' / '+name,font=font,fill='white')
    draw.text((15,1000),'Blue vertex: retained native UV anchor. Orange vertices: inferred crotch. Wire overlays include backfaces.',font=font,fill='white')
    draw.text((15,1035),'Face 18201; original altitude 0.095 mm. Revised altitude '+format(metrics['Revised / surface constrained']['minimumAltitudeMm'],'.3f')+' mm.',font=font,fill='white')
    im.save(OUT/'inner-thigh-triangle-check.png');(OUT/'inner-thigh-triangle-check.json').write_text(json.dumps(metrics,indent=2)+'\n')

if __name__=='__main__':run()
