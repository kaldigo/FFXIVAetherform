"""Assemble current-only review sheets, including explicitly rejected attempts."""
import argparse,json,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reconstruct_gear_normals import GearNormalField
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from review_latest_ten import gallery


def render_failed(case):
    folder=Path(case['folder']);root=folder/'run';out=folder/'rejected-current-stages.png'
    if out.exists():return
    path=root/'reconstruction/normal-map-reference.npz'
    if not path.exists():return
    s=np.load(path);t=s['triangles'];cfg=json.loads(Path(case['config']).read_text());a=json.loads((root/'analysis.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);points=[s['position']];columns=[('Original + normals',None),('Curved scaffold',np.load(root/'reconstruction/control.npz')['position']),('Unaccepted integration',s['position'])]
    if (root/'reconstruction/coupling.npz').exists():
        c=np.load(root/'reconstruction/coupling.npz');columns[-1]=('REJECTED separation',c['before']+c['displacement'])
    bounds_points=np.concatenate([s['sourcePosition'].reshape(-1,3)]+[q for _,q in columns if q is not None]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);image=Image.new('RGB',(1500,1220),'#18202a');draw=ImageDraw.Draw(image);skin=np.zeros(len(t),bool);skin[a['skinFace']]=1;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);native_colors=np.array([[111,173,195] if a['materialRoles'][str(int(m))]['role']=='skin' else [220,180,115] for m in s['sourceMaterial']])
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(bounds_points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(label,q) in enumerate(columns):
            tri=s['sourcePosition'] if q is None else q[t];ns=None if q is None else normals(q,t)[t];sampler=field.sample if q is None else None;cs=native_colors if q is None else colors;layer,_,_=raster(tri,view,bounds,(500,340),vertex_normals=ns,normal_sampler=sampler,face_colors=cs,tight_bounds=True);image.paste(layer,(col*500,row*375+42));draw.text((col*500+8,row*375+10),view.title()+' / '+label,font=font,fill='white')
    draw.text((10,1165),'REJECTED CURRENT ATTEMPT / '+case['name']+' / no current AF refit produced.',font=font,fill='#ffaaaa');image.save(out)


def assemble(output):
    root=Path(output);rows=gallery(root);saved_analysis=bool(json.loads((root/'cases.json').read_text()).get('analysisBatch'));font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);notes=json.loads((root/'observations.json').read_text()) if (root/'observations.json').exists() else {};cards=[]
    for row in rows:
        if row['status']=='failed-current-stage':render_failed(row)
        folder=Path(row['folder']);picture=folder/('shape-comparison.png' if row['status']=='current-preview-complete' else 'rejected-current-stages.png');rel=row['model'];text=''.join('<p>'+html.escape(x)+'</p>' for x in notes.get(row['model'],[]));cards.append('<section><h2>'+html.escape(row['name'])+'</h2><p>'+row['status']+'</p>'+text+('<a href="'+rel+'/'+picture.name+'"><img src="'+rel+'/'+picture.name+'"></a>' if picture.exists() else '<pre>'+html.escape(row.get('error','Pending'))+'</pre>')+'<a href="'+rel+'/result.json">Report</a></section>')
    for start in [0,5]:
        subset=rows[start:start+5];step=425 if saved_analysis else 390;image=Image.new('RGB',(1440,len(subset)*step+60),'#18202a');draw=ImageDraw.Draw(image);draw.text((12,12),'Original / neutral reconstruction / AF refit — original normal maps applied' if saved_analysis else 'Current ten-outfit review / source vs AF / failed attempts explicitly marked',font=font,fill='white')
        for i,row in enumerate(subset):
            y=60+i*step;folder=Path(row['folder']);draw.text((10,y),row['name'],font=font,fill='white');p=folder/'contact-row.png'
            if row['status']=='current-preview-complete' and p.exists():
                picture=Image.open(folder/'shape-comparison.png').crop((0,0,1500,390)).resize((1440,374),Image.Resampling.LANCZOS) if saved_analysis else Image.open(p);image.paste(picture,(0,y+35))
            else:
                draw.text((12,y+65),'NO CURRENT REFIT: '+row.get('failedStage',row['status']),font=font,fill='#ffaaaa');draw.text((12,y+100),row.get('error','Pending')[:115],font=font,fill='#ffaaaa');q=folder/'rejected-current-stages.png'
                if q.exists():
                    thumbnail=Image.open(q);thumbnail.thumbnail((800,235));image.paste(thumbnail,(12,y+140))
        image.save(root/('contact-sheet-'+str(start//5+1)+'.png'))
    scope='Saved analysis and construction constraints reused byte-for-byte. Fresh neutral reconstruction, separation, bindings, refit, cleanup, support routing and images for all ten. Original normal maps and strengths are applied to the original, reconstruction and AF columns.' if saved_analysis else 'Only density preparation is reused. Fresh analysis, reconstruction, separation, bindings, refit, cleanup, applicable support routing and images.'
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Current ten-outfit issues</title><style>body{background:#18202a;color:#edf2f7;font:16px system-ui;max-width:1550px;margin:auto;padding:20px}a{color:#8edcfa}img{width:100%}section{border-top:1px solid #586373;margin:32px 0}pre{white-space:pre-wrap}</style><h1>Current ten-outfit review</h1><p>Every attempt uses the same frozen current code. '+scope+' Rejected candidates are labelled; no historical AF image replaces a failed attempt. Contact flags are reviewed by native lineage rather than raw pair counts. These are shape previews; production geometry acceptance is separate.</p>'+''.join(cards),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output');args=parser.parse_args();assemble(args.output)
