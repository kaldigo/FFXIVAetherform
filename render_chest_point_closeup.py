"""Matched-height front renders for judging the centre chest landmark."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from surface_diagnostics import raster


def run():
    out=Path('outputs/chest-point-row-audit');out.mkdir(exist_ok=True)
    pairs=np.load('outputs/fitting-point-overlay-v1/paired-fitting-points.npz');names=list(pairs['names']);centre=names.index('Point004')
    af=Path(json.loads(Path('af-fitting-mesh.json').read_text())['artifacts']['af-fitting-reference.npz']['path'])
    versions=[('Vanilla',Path('outputs/bra-postprocess-v5/body-fit-reference.npz'),pairs['vanillaPosition'],'#61d8ff'),('AF',af,pairs['afPosition'],'#ffba65')]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',23);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    bounds=(-80,80,1185,1310);size=(900,800);scale=min(size[0]/160,size[1]/125)
    def project(p):return size[0]/2+p[0]*scale,size[1]/2-(p[1]-1247.5)*scale
    im=Image.new('RGB',(1800,910),'#182129');draw=ImageDraw.Draw(im)
    for col,(label,path,p,color) in enumerate(versions):
        d=np.load(path);v=d['position'];t=d['triangles'];selected=(v[t][...,1].max(1)>1180)&(v[t][...,1].min(1)<1320)
        layer=raster(v[t[selected]],'front',bounds,size,vertex_normals=d['normal'][selected])[0];ld=ImageDraw.Draw(layer)
        for y in [1200,1225,1250,1275,1300]:
            yy=project([0,y,0])[1];ld.line([(0,yy),(900,yy)],fill='#587581',width=1);ld.text((8,yy-25),f'{y} mm',font=small,fill='#d0dce0')
        visible=(abs(p[:,0])<80)&(p[:,1]>1185)&(p[:,1]<1310)&(p[:,2]>65)
        for i in np.flatnonzero(visible):
            x,y=project(p[i]);ld.ellipse((x-5,y-5,x+5,y+5),fill=color,outline='#182129',width=1)
        x,y=project(p[centre]);ld.ellipse((x-11,y-11,x+11,y+11),outline='#ffed99',width=3)
        labelpoint=(x-65,y-140);ld.line([(x+10,y-8),(labelpoint[0]-8,labelpoint[1]+12)],fill='#ffed99',width=2)
        ld.text(labelpoint,'004 (centre)',font=font,fill='#ffed99');ld.text((labelpoint[0],labelpoint[1]+27),f'Y {p[centre,1]:.2f} mm',font=small,fill='#ffed99')
        for name,offset in [('Point008',(-65,-29)),('Point048',(12,-29)),('Point013',(-70,12)),('Point053',(12,12))]:
            i=names.index(name);xx,yy=project(p[i]);ld.text((xx+offset[0],yy+offset[1]),name[-3:],font=small,fill=color)
        im.paste(layer,(col*900,55));draw.text((col*900+20,12),label+' / front',font=font,fill='white')
    draw.text((20,870),'Same camera, scale and world height. Centre 004 is ringed in yellow. Meshes and point files unchanged.',font=font,fill='white');im.save(out/'chest-points-front-closeup.png')
    # Direct comparison concentrated on the centre and its closest flanks.
    bounds=(-32,32,1230,1275);size=(1100,800);scale=min(1100/64,800/45)
    def xy(p):return 550+p[0]*scale,400-(p[1]-1252.5)*scale
    im=Image.new('RGB',(1100,900),'#182129');draw=ImageDraw.Draw(im)
    for y in [1235,1240,1245,1250,1255,1260,1265,1270]:
        yy=xy([0,y,0])[1];draw.line([(0,yy+50),(1100,yy+50)],fill='#354552');draw.text((8,yy+28),str(y),font=small,fill='#b9c9cf')
    for label,path,p,color in versions:
        select=(abs(p[:,0])<32)&(p[:,1]>1230)&(p[:,1]<1275)&(p[:,2]>65)
        for i in np.flatnonzero(select):
            x,y=xy(p[i]);y+=50;draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=3)
        x,y=xy(p[centre]);y+=50;draw.ellipse((x-12,y-12,x+12,y+12),outline=color,width=3)
        dx=45 if label=='AF' else -270;dy=-35 if label=='AF' else 18
        draw.line([(x+(-10 if dx<0 else 10),y),(x+dx+(240 if dx<0 else 0),y+dy+13)],fill=color,width=2)
        draw.text((x+dx,y+dy),f'{label} 004 / Y {p[centre,1]:.2f}',font=font,fill=color)
    draw.text((20,10),'Centre-point overlay / front / world Y in mm',font=font,fill='white')
    draw.text((20,860),'Cyan: vanilla    Orange: AF    Original positions; no alignment shift',font=font,fill='white');im.save(out/'centre-point-height-overlay.png')
    print('Saved matched chest close-up and centre-point overlay')


if __name__=='__main__':run()

