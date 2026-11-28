"""Compare rear fitting bridge with its accepted AF fitting parent."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from clean_reference import normals
from surface_diagnostics import raster
from review_af_fitting_genital import cut_segments


def run(folder='outputs/af-rear-cleft-v1'):
    out=Path(folder);d=np.load(out/'af-fitting-reference.npz');t=d['triangles']
    previous='Previous rear bridge' if 'rearTaperModifiedVertex' in d else 'Accepted fitting mesh'
    im=Image.new('RGB',(1400,1500),'#182129');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for col,(label,v) in enumerate([(previous,d['previousRearPosition']),('Rear bridge candidate',d['position'])]):
        n=normals(v,t)
        for row,(view,bounds,title) in enumerate([('back',(-140,140,820,1030),'Rear'),('under',(-100,100,-120,15),'Under'),('side',(-120,20,830,1010),'Centre cutaway')]):
            selected=np.ones(len(t),bool) if row<2 else (v[t][...,0].max(1)<-.2)
            im.paste(raster(v[t[selected]],view,bounds,(700,450),vertex_normals=n[t[selected]])[0],(col*700,row*500+45));draw.text((col*700+15,row*500+10),label+' / '+title,font=font,fill='white')
    im.save(out/'rear-cleft-comparison.png')
    im.crop((0,0,1400,1000)).save(out/'rear-cleft-overview.png')
    detail=Image.new('RGB',(1400,1000),'#182129');dd=ImageDraw.Draw(detail)
    for col,(label,v) in enumerate([(previous,d['previousRearPosition']),('Revised junction',d['position'])]):
        n=normals(v,t)
        for row,(view,bounds) in enumerate([('back',(-45,45,840,900)),('under',(-45,45,-95,-5))]):
            detail.paste(raster(v[t],view,bounds,(700,450),vertex_normals=n[t])[0],(col*700,row*500+45));dd.text((col*700+15,row*500+10),label+(' / rear' if row==0 else ' / under'),font=font,fill='white')
    detail.save(out/'rear-junction-detail.png')
    if 'rearTurnModifiedVertex' in d:
        turn=Image.new('RGB',(1400,1000),'#182129');td=ImageDraw.Draw(turn)
        for col,(label,v) in enumerate([('Current / lower turn',d['previousRearPosition']),('Revised / gradual AF curve',d['position'])]):
            n=normals(v,t)
            for row,(view,bounds) in enumerate([('side',(-110,0,840,935)),('under',(-45,45,-110,-5))]):
                selected=np.ones(len(t),bool) if row else v[t][...,0].max(1)<-.2
                turn.paste(raster(v[t[selected]],view,bounds,(700,450),vertex_normals=n[t[selected]])[0],(col*700,row*500+45));td.text((col*700+15,row*500+10),label+(' / cutaway' if row==0 else ' / under'),font=font,fill='white')
        turn.save(out/'rear-turn-comparison.png')
        profile=Image.new('RGB',(1100,780),'#182129');pd=ImageDraw.Draw(profile)
        def point(p):return 85+(p[2]+110)*8,690-(p[1]-840)*6.2
        for y in range(850,936,15):
            pd.line([point([0,y,-110]),point([0,y,0])],fill='#354552');pd.text((20,point([0,y,0])[1]-10),str(y),font=font,fill='white')
        for v,color in [(d['previousRearPosition'],'#72bbff'),(d['position'],'#7ce3ba')]:
            for a,b in cut_segments(v[t],0,.2):
                if min(a[2],b[2])>=-110 and max(a[2],b[2])<=0 and min(a[1],b[1])>=840 and max(a[1],b[1])<=940:pd.line([point(a),point(b)],fill=color,width=3)
        pd.text((55,15),'AF centre section / gradual rear-to-under turn',font=font,fill='white')
        pd.text((55,730),'Blue: current    Green: revised    Actual mesh sections; world Y/Z in mm.',font=font,fill='white');profile.save(out/'rear-turn-profile-comparison.png')
    im=Image.new('RGB',(1400,840),'#182129');draw=ImageDraw.Draw(im)
    for j,y in enumerate([855,880,905,930,955,980]):
        x0=j%3*460;y0=35+j//3*360;draw.text((x0+20,y0),f'Cross section / Y {y} mm',font=font,fill='white')
        for v,color in [(d['previousRearPosition'],'#ffbc70'),(d['position'],'#7ce3ba')]:
            seg=cut_segments(v[t],1,y)
            for a,b in seg:
                if max(abs(a[0]),abs(b[0]))<65 and max(a[2],b[2])<0:
                    draw.line([(x0+230+a[0]*3,y0+290+a[2]*2),(x0+230+b[0]*3,y0+290+b[2]*2)],fill=color,width=3)
    draw.text((40,790),'Orange: previous    Green: revised    Exact mesh sections; equal horizontal/vertical scales across panels.',font=font,fill='white')
    im.save(out/'rear-cleft-sections.png')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?',default='outputs/af-rear-cleft-v1');run(p.parse_args().folder)
