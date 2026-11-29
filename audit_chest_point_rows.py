"""Audit inherited cleavage constraints without modifying wrap inputs."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def run():
    out=Path('outputs/chest-point-row-audit');out.mkdir(exist_ok=True)
    d=np.load('outputs/fitting-point-overlay-v1/paired-fitting-points.npz');names=list(d['names']);v=d['vanillaPosition'];a=d['afPosition'];dy=a[:,1]-v[:,1]
    rows=[]
    for height in [1174.,1200.1,1226.3,1252.4]:
        selected=(abs(a[:,1]-height)<1)&(abs(a[:,0])<90)&(a[:,2]>75)
        ids=np.flatnonzero(selected);ids=ids[np.argsort(a[ids,0])];flanks=ids[abs(a[ids,0])>=18]
        rows.append(dict(height=height,ids=ids,flankMedianDy=float(np.median(dy[flanks]))))
    im=Image.new('RGB',(1500,830),'#182129');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    row=rows[-1]['ids']
    def position(x,y):return 80+(x+90)*3.55,700-(y-1240)*24
    for height in [1245,1250,1255,1260]:
        draw.line([position(-90,height),position(90,height)],fill='#354552');draw.text((15,position(0,height)[1]-10),str(height),font=font,fill='white')
    for p,color in [(v,'#61d8ff'),(a,'#ffba65')]:
        ids=row[np.argsort(p[row,0])];draw.line([position(*q[:2]) for q in p[ids]],fill=color,width=2)
        for i in row:
            x,y=position(*p[i,:2]);draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
    for name,dx,dylabel in [('Point004',5,25),('Point043',-95,-30),('Point083',10,-30)]:
        i=names.index(name);x,y=position(*v[i,:2]);draw.text((x+dx,y+dylabel),name,font=font,fill='#61d8ff')
    draw.text((40,15),'Upper breast control row / world X,Y (mm)',font=font,fill='white')
    draw.text((40,755),'Cyan: vanilla   Orange: AF',font=font,fill='white')
    def delta(x,y):return 850+(x+90)*3.1,675-(y+12)*32
    for height in [-10,-5,0,5]:
        draw.line([delta(-90,height),delta(90,height)],fill='#354552');draw.text((790,delta(0,height)[1]-10),str(height),font=font,fill='white')
    for r,color in zip(rows,['#8996c9','#d4b77a','#78c4f0','#f08b8b']):
        ids=r['ids'];draw.line([delta(a[i,0],dy[i]) for i in ids],fill=color,width=3)
    draw.text((785,15),'AF minus vanilla Y / across control rows',font=font,fill='white')
    draw.text((785,755),'Red: upper breast row   Other rows: below',font=font,fill='white')
    draw.text((40,795),'Connecting lines show control rows, not actual mesh edges. No mesh or point addresses changed.',font=font,fill='white');im.save(out/'cleavage-row-diagnostic.png')
    stages=[('../.work/flap-free-atlas-full-body-20261121/accepted-controls.npz','source','original'),('outputs/working-body-4x/paired-landmarks-candidate.npz','sourcePosition','targetPosition'),('outputs/bra-postprocess-v5/paired-landmarks-candidate.npz','sourcePosition','targetPosition')]
    records=[]
    for path,sk,tk in stages:
        stage=np.load(path);lookup={str(n):i for i,n in enumerate(stage['names'])}
        for name in ['Point003','Point004','Point008','Point043','Point083']:
            i=lookup[name];records.append(dict(stage=path,name=name,vanilla=stage[sk][i].tolist(),af=stage[tk][i].tolist(),dy=float(stage[tk][i,1]-stage[sk][i,1])))
    with (out/'chest-point-rows.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['name','vanilla_x','vanilla_y','vanilla_z','af_x','af_y','af_z','af_minus_vanilla_y'])
        for i in np.unique(np.concatenate([r['ids'] for r in rows])):w.writerow([names[i],*v[i],*a[i],dy[i]])
    centre=names.index('Point004');left=names.index('Point043');right=names.index('Point083')
    report=dict(upperRowFlankMedianDyMm=rows[-1]['flankMedianDy'],centreDyMm=float(dy[centre]),centreVersusFlankDisplacementDifferenceMm=float(dy[centre]-rows[-1]['flankMedianDy']),nearCentrePairWidthVanillaMm=float(v[right,0]-v[left,0]),nearCentrePairWidthAfMm=float(a[right,0]-a[left,0]),stages=records,conclusion='Inherited upper cleavage point constraints have a different vertical displacement pattern and strongly compressed near-centre spacing. Plausible source of line bending, not proof of the cause in a specific garment. Barycentric replay correctness does not establish anatomical correspondence. No current inputs changed.')
    (out/'chest-point-row-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:val for k,val in report.items() if k!='stages'},indent=2))


if __name__=='__main__':run()
