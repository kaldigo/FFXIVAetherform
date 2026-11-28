"""Render the selected complete AF fitting mesh and joined lower surface."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from clean_reference import normals
from surface_diagnostics import raster
from review_af_fitting_genital import cut_segments


def run(manifest_path='af-fitting-mesh.json'):
    manifest=json.loads(Path(manifest_path).read_text());source=Path(manifest['artifacts']['af-fitting-reference.npz']['path']);out=source.parent
    d=np.load(source);v=d['position'];t=d['triangles'];n=normals(v,t);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',23)
    im=Image.new('RGB',(1950,1100),'#182129');draw=ImageDraw.Draw(im)
    for i,(view,title,bounds) in enumerate([('front','Front',(-500,500,100,1490)),('back','Rear',(-500,500,100,1490)),('side','Side',(-500,500,100,1490))]):
        im.paste(raster(v[t],view,bounds,(650,1000),vertex_normals=n[t])[0],(i*650,55));draw.text((i*650+20,15),title,font=font,fill='white')
    draw.text((25,1060),'AF fitting mesh / Small chest + Medium B legs / geometry normals, no normal-map texture',font=font,fill='white')
    im.save(out/'af-fitting-full-body.png')
    im=Image.new('RGB',(1400,1100),'#182129');draw=ImageDraw.Draw(im)
    views=[('front','Front / joined lower body',(-110,110,810,1010)),('back','Rear / joined lower body',(-110,110,810,1010)),('under','Under / front-to-rear surface',(-90,90,-120,100)),('side','Side / centre cutaway',(-120,100,825,1015))]
    for i,(view,title,bounds) in enumerate(views):
        x=i%2*700;y=i//2*550;selected=np.ones(len(t),bool) if i<3 else v[t][...,0].max(1)<-.2
        im.paste(raster(v[t[selected]],view,bounds,(700,490),vertex_normals=n[t[selected]])[0],(x,y+45));draw.text((x+15,y+8),title,font=font,fill='white')
    im.save(out/'af-fitting-lower-joins.png')
    # A continuous centre section includes both edited patches and the
    # untouched strip between them, without smoothing the plotted line.
    selected=(abs(v[t][...,0]).min(1)<3)&(v[t][...,1].max(1)>825)&(v[t][...,1].min(1)<1010)
    im=Image.new('RGB',(1300,800),'#182129');draw=ImageDraw.Draw(im)
    def project(p):return (70+(p[2]+120)*4.8,720-(p[1]-825)*3.3)
    for y in range(850,1001,25):
        a=project([0,y,-120]);b=project([0,y,120]);draw.line([a,b],fill='#354552');draw.text((15,a[1]-10),str(y),font=font,fill='white')
    for a,b in cut_segments(v[t[selected]],0,.2):draw.line([project(a),project(b)],fill='#7ce3ba',width=3)
    draw.text((55,15),'Joined centre section / X = 0.2 mm / rear at left, front at right',font=font,fill='white')
    draw.text((55,755),'Actual triangles; no curve smoothing. World Y / Z in mm.',font=font,fill='white')
    im.save(out/'af-fitting-joined-centre-section.png')
    print('Saved complete body, lower joins and continuous centre-section review')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',nargs='?',default='af-fitting-mesh.json');run(p.parse_args().manifest)
