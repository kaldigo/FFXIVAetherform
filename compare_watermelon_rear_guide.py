"""Read-only comparison of original Watermelon 2B cloth and AF rear joins."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from clean_reference import normals
from reference_surface import write_obj
from review_af_fitting_genital import cut_segments
from surface_diagnostics import raster


def run():
    path=Path('../.work/2b-yab-panty-v1/source-geometry.json');records=json.loads(path.read_text());gear=next(r for r in records if r['id']=='gear');body=next(r for r in records if r['id']=='small')['meshes'][0]
    source_body=np.array(body['positions']);source_tri=np.array(body['indices']).reshape(-1,3)
    d=np.load('outputs/af-rear-cleft-v2/af-fitting-reference.npz');t=d['triangles'];mask=d['group']=='legs';target=d['sourcePosition'][t[mask]];src=source_body[source_tri]
    uv_difference=np.array(body['uv'])[source_tri]-d['uv'][mask];uv_error=float(abs(uv_difference-np.round(uv_difference)).max());assert uv_error<1e-7
    # Only broad exposed rear flanks establish scale. The cleft and cloth
    # do not determine the alignment and therefore remain independent evidence.
    selected=(abs(src[...,0])>35)&(abs(src[...,0])<110)&(src[...,1]>855)&(src[...,1]<1000)&(src[...,2]<-20)
    scale=[];offset=[]
    for k in range(3):
        coef=np.linalg.lstsq(np.c_[src[...,k][selected],np.ones(selected.sum())],target[...,k][selected],rcond=None)[0];scale.append(coef[0]);offset.append(coef[1])
    scale=np.array(scale);offset=np.array(offset);assert np.all(scale>0)
    flag=1<<gear['attributes'].index('atr_dv_c');cloth=gear['meshes'][1];sub=next(s for s in cloth['submeshes'] if s['flags']==flag)
    ct=np.array(cloth['indices']).reshape(-1,3)[sub['start']//3:(sub['start']+sub['count'])//3];cv=np.array(cloth['positions'])*scale+offset
    # Matching garment-owned skin, never both Standard and Small options.
    skin=next(m for m in gear['meshes'] if m['material'].endswith('_bibo.mtrl') and any(s['flags']==flag for s in m['submeshes']))
    st=np.concatenate([np.array(skin['indices']).reshape(-1,3)[s['start']//3:(s['start']+s['count'])//3] for s in skin['submeshes'] if s['flags']==flag]);sv=np.array(skin['positions'])*scale+offset
    used,ct=np.unique(ct,return_inverse=True);cv=cv[used];ct=ct.reshape(-1,3)
    used,st=np.unique(st,return_inverse=True);sv=sv[used];st=st.reshape(-1,3)
    gv=np.r_[cv,sv];gt=np.r_[ct,st+len(cv)]
    out=Path('outputs/af-watermelon-rear-guide');out.mkdir(exist_ok=True)
    write_obj(out/'Watermelon-2B-Small-aligned-guide.obj',gv,gt,normals(gv,gt)[gt],np.zeros((*gt.shape,2)),np.array(['guide']*len(gt)))
    new=np.load('outputs/af-rear-cleft-v3/af-fitting-reference.npz')['position']
    versions=[('AF / rear v2',d['position'],t),('Original Watermelon 2B / aligned',gv,gt),('AF / rounded turn v3',new,t)]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);im=Image.new('RGB',(1800,1380),'#182129');draw=ImageDraw.Draw(im)
    for col,(label,v,f) in enumerate(versions):
        n=normals(v,f)
        for row,(view,bounds) in enumerate([('back',(-110,110,825,1015)),('under',(-80,80,-120,100)),('side',(-120,100,825,1015))]):
            take=np.ones(len(f),bool) if row<2 else v[f][...,0].max(1)<-.2
            im.paste(raster(v[f[take]],view,bounds,(600,400),vertex_normals=n[f[take]])[0],(col*600,row*460+50));draw.text((col*600+12,row*460+12),label,font=font,fill='white')
    im.save(out/'watermelon-rear-shape-comparison.png')
    im=Image.new('RGB',(1400,850),'#182129');draw=ImageDraw.Draw(im)
    for col,x in enumerate([.2,15.]):
        left=col*700+65
        def point(p):return left+(p[2]+110)*4.8,740-(p[1]-840)*4.1
        for y in [850,875,900,925,950,975]:
            draw.line([point([0,y,-110]),point([0,y,10])],fill='#354552');draw.text((left-48,point([0,y,0])[1]-10),str(y),font=font,fill='white')
        for v,f,color in [(d['position'],t,'#72bbff'),(cv,ct,'#ffbc70'),(new,t,'#7ce3ba')]:
            for a,b in cut_segments(v[f],0,x):
                if max(a[2],b[2])<10 and min(a[1],b[1])>835 and max(a[1],b[1])<995:draw.line([point(a),point(b)],fill=color,width=3)
        draw.text((left,15),f'Actual profile / X {x} mm',font=font,fill='white')
    draw.text((40,805),'Blue: AF v2   Orange: aligned original 2B cloth   Green: AF v3   Rear at left; mm.',font=font,fill='white');im.save(out/'watermelon-rear-profiles.png')
    report=dict(sourceInspection=path.as_posix(),inspectionSha256=hashlib.sha256(path.read_bytes()).hexdigest(),originalGearPath=gear['path'],originalGearSha256=gear['sha256'],variant='Small Watermelon; atr_dv_c only',clothTriangles=len(ct),nativeBodyUvCornerMaxError=uv_error,alignment='Independent positive axis scales and translations fitted on corresponding exposed rear flank body corners; no cleft or cloth fit',scale=scale.tolist(),offsetMm=offset.tolist(),alignmentRmsMm=float(np.sqrt(np.mean((src[selected]*scale+offset-target[selected])**2))),scope='Read-only curvature guidance, not a fitted AF garment or an exact target. Anisotropic scaling affects angles and curvature; compare trends, not absolute source curvature. No source assets or accepted AF geometry changed.')
    (out/'watermelon-guide-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':run()
