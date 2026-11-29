"""Matched rear/side geometry and exact centre-plane profiles of support trials."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from surface_diagnostics import raster
from clean_reference import normals
from review_garment_batch import bounds_for

BASE=Path('outputs/ten-piece-generic-v2/c0201e6043_top/run')
ROTATED=Path('outputs/ao-dai-supported-skirt-v1')
OUT=Path('outputs/ao-dai-supported-skirt-bind-pose-v1')


def sections(vertices,triangles,domain):
    tri=vertices[triangles[domain]];take=(tri[:,:,0].min(1)<=0)&(tri[:,:,0].max(1)>=0);tri=tri[take];segments=[]
    for cell in tri:
        points=[]
        for i,j in [(0,1),(1,2),(2,0)]:
            a,b=cell[i],cell[j]
            if abs(a[0])<1e-8:points.append(a)
            if a[0]*b[0]<0:points.append(a+(b-a)*(-a[0]/(b[0]-a[0])))
        if len(points)<2:continue
        p=np.unique(np.round(points,8),axis=0)
        if len(p)==2:segments.append(p[:,[2,1]]*[-1,1])
    return segments


def run():
    source=np.load(BASE/'reconstruction/normal-map-reference.npz');old=np.load(BASE/'postprocess/mesh.npz');new=np.load(OUT/'mesh.npz');control=np.load(ROTATED/'mesh.npz');d=np.load(OUT/'guide.npz');t=new['triangles'];p=source['position'];q=old['position'];v=new['position'];rot=control['position'];domain=d['domainFace'];palette=np.full((len(t),3),[220,180,115]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    points=np.r_[p,q,v];im=Image.new('RGB',(1500,1010),'#18202a');draw=ImageDraw.Draw(im)
    for row,view in enumerate(['back','side']):
        bounds=bounds_for(points,view)
        for col,(title,vertices) in enumerate([('Reconstructed vanilla',p),('Current AF',q),('Support-driven rear',v)]):
            layer,_,_=raster(vertices[t],view,bounds,(500,430),vertex_normals=normals(vertices,t)[t],face_colors=palette,tight_bounds=True);im.paste(layer,(500*col,35+row*475));draw.text((500*col+10,7+row*475),view.title()+' / '+title,font=font,fill='white')
    draw.text((12,965),'Source hanging orientation retained. Waist, skin and all other regions remain exactly fixed.',font=font,fill='white');im.save(OUT/'rear-support-comparison.png')
    move=d['movementMm'];maximum=float(np.ceil(move.max()/10)*10);im=Image.new('RGB',(1000,1010),'#18202a');draw=ImageDraw.Draw(im)
    for col,view in enumerate(['back','side']):
        layer,face,bc=raster(v[t],view,bounds_for(points,view),(500,920),vertex_normals=normals(v,t)[t],face_colors=palette,tight_bounds=True);pixels=np.array(layer);valid=face>=0;u=np.clip(np.sum(bc[valid]*move[t[face[valid]]],axis=1)/maximum,0,1);pixels[valid]=np.c_[40+215*u,80+100*(1-u),220*(1-u)+30*u].astype(np.uint8);im.paste(Image.fromarray(pixels),(500*col,40));draw.text((500*col+10,8),view.title()+' / movement 0–'+str(int(maximum))+' mm',font=font,fill='white')
    draw.text((12,980),'Unlit position difference from the current result. Blue 0; red '+str(int(maximum))+' mm.',font=font,fill='white');im.save(OUT/'movement-map.png')
    plots=[('Source',p,'#eab764'),('Current',q,'#ef7272'),('Support footprint tilt',rot,'#ba91e3'),('Source hanging orientation',v,'#72e3d5')];curves=[(label,sections(x,t,domain),color) for label,x,color in plots]
    im=Image.new('RGB',(1200,1000),'#18202a');draw=ImageDraw.Draw(im)
    for col,(title,xrange,yrange) in enumerate([('Rear centre profile',(50,510),(0,1080)),('Waist / seat detail',(30,200),(650,1060))]):
        x0=70+600*col;y0=70;w=470;h=820
        def xy(a):return x0+(a[0]-xrange[0])/(xrange[1]-xrange[0])*w,y0+h-(a[1]-yrange[0])/(yrange[1]-yrange[0])*h
        draw.text((x0,y0-40),title,font=font,fill='white')
        for x in np.linspace(*xrange,5):
            px,_=xy((x,yrange[0]));draw.line((px,y0,px,y0+h),fill='#344555');draw.text((px-15,y0+h+8),str(round(x)),font=font,fill='white')
        for y in np.linspace(*yrange,7):
            _,py=xy((xrange[0],y));draw.line((x0,py,x0+w,py),fill='#344555');draw.text((x0-55,py-10),str(round(y)),font=font,fill='white')
        for label,segments,color in curves:
            for segment in segments:
                if (segment[:,0]>=xrange[0]).all() and (segment[:,0]<=xrange[1]).all() and (segment[:,1]>=yrange[0]).all() and (segment[:,1]<=yrange[1]).all():draw.line([xy(a) for a in segment],fill=color,width=2)
        draw.text((x0,y0+h+42),'Rearward depth (mm); vertical = height (mm)',font=font,fill='white')
    for i,(label,_,color) in enumerate(curves):draw.text((15+300*i,960),label,font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17),fill=color)
    im.save(OUT/'centre-profile-comparison.png')
    print('Saved matched geometry, movement map and centre-plane profiles',flush=True)

if __name__=='__main__':run()
