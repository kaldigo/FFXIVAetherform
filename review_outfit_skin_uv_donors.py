"""Inspect requested native outfit skin UVs as correspondence donors, without refitting."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from investigate_coatee import load_meshes
from compare_vanilla_bibo_uv import unfold,edges
from review_shared_uv_coverage import mask
from tighten_af_genital import coverage_rows
from surface_diagnostics import raster


SOURCES={
 'stock_top':('../.work/uv-stock-lines-20261119/decoded/stock-top.json','Stock top skin','top'),
 'stock_legs':('../.work/uv-stock-lines-20261119/decoded/stock-dwn.json','Stock leg skin','legs'),
 'lunar_top':('outputs/summer-uv-review/decoded/c0201e0049_top.json','Lunar Summer Halter','top'),
 'lunar_legs':('outputs/summer-uv-review/decoded/c0201e0049_dwn.json','Lunar Summer Tanga','legs'),
 'sunset':('outputs/summer-uv-review/decoded/c0201e6137_top.json','Summer Sunset Beach Cover-up','top'),
 'socialite_top':('outputs/summer-uv-review/decoded-extra/c0201e6066_top.json',"Far Eastern Socialite Dress",'top'),
 'socialite_legs':('outputs/summer-uv-review/decoded-extra/c0201e6066_dwn.json',"Far Eastern Socialite Skirt",'legs'),
 'viera_top':('outputs/summer-uv-review/decoded-extra/c1801e0581_top.json','Viera Chestwrap','top'),
 'viera_legs':('outputs/summer-uv-review/decoded-extra/c1801e0581_dwn.json','Viera Pantalettes','legs')}


def run():
    out=Path('outputs/summer-uv-review');out.mkdir(exist_ok=True);sources={};masks={};report=[]
    af=np.load('outputs/af-rear-cleft-v3/af-fitting-reference.npz');target=mask(af['uv']);regions={g:mask(af['uv'][af['group']==g]) for g in ['top','legs']}
    for key,(path,name,slot) in SOURCES.items():
        s,meshes,_=load_meshes(path,1023);body=[(m,a) for m,a in meshes if m['material'].endswith('b0001_a.mtrl')]
        p=np.concatenate([a[0] for m,a in body]);uv=unfold(np.concatenate([a[2] for m,a in body]),p);cross=uv[:,1]-uv[:,0];other=uv[:,2]-uv[:,0];valid=abs(cross[:,0]*other[:,1]-cross[:,1]*other[:,0])>1e-12
        p,uv=p[valid],uv[valid];sources[key]=dict(p=p,uv=uv,name=name,slot=slot,sha256=s['sha256'],path=path,materials=[m['material'] for m,a in body]);masks[key]=mask(uv)
    baseline=masks['stock_top']|masks['stock_legs'];combined=baseline.copy();sequence=[('Stock skin + UV conversion',baseline.copy())]
    groups=[('Lunar Summer Set',['lunar_top','lunar_legs']),('+ Summer Sunset Cover-up',['sunset']),('+ Far Eastern Socialite',['socialite_top','socialite_legs']),('+ Viera racial clothing',['viera_top','viera_legs'])]
    for label,keys in groups:
        for key in keys:combined|=masks[key]
        sequence.append((label,combined.copy()))
    stock={slot:sources['stock_'+('top' if slot=='top' else 'legs')] for slot in ['top','legs']}
    paired={}
    for key,src in sources.items():
        if key.startswith('stock'):continue
        original=stock[src['slot']];uv=original['uv'].mean(1);p=original['p'].mean(1)
        # Restrict the comparison to chest/pelvis: identical UV locations,
        # with no spatial fitting or nearest-position choice.
        local=(p[:,1]>1100) if src['slot']=='top' else (p[:,1]>810)
        uv,p=uv[local],p[local];tri=np.arange(len(src['uv'])*3).reshape(-1,3)
        A,missing=coverage_rows(src['uv'].reshape(-1,2),tri,uv);mapped=A@src['p'].reshape(-1,3);valid=np.ones(len(uv),bool);valid[missing]=False
        delta=np.linalg.norm(mapped[valid]-p[valid],axis=1)
        paired[key]=dict(stock=p[valid],donor=mapped[valid],uv=uv[valid],distance=delta)
        row=dict(key=key,name=src['name'],slot=src['slot'],sourceSha256=src['sha256'],materials=src['materials'],skinTriangles=len(src['p']),newUvPixelsBeyondStock=int((target&masks[key]&~baseline).sum()),uvToStockSamples=int(valid.sum()),stockSamplesNotExposed=len(missing),sameUvWorldDistanceMm=dict(median=float(np.median(delta)),p95=float(np.percentile(delta,95)),maximum=float(delta.max())) if len(delta) else None)
        row['sharedSamplesOver1mm']=int((delta>1).sum())
        row['largestSharedUvDisplacements']=[dict(uv=uv[valid][i].tolist(),stock=p[valid][i].tolist(),donor=mapped[valid][i].tolist(),distanceMm=float(delta[i])) for i in np.argsort(delta)[-3:][::-1]]
        report.append(row)
    coverage=[dict(stage=label,uvFootprintCoverage=float((target&m).sum()/target.sum()),parts={g:float((region&m).sum()/region.sum()) for g,region in regions.items()}) for label,m in sequence]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);im=Image.new('RGB',(2400,1640),'#182129');draw=ImageDraw.Draw(im)
    panels=[('Lunar Summer skin only',masks['lunar_top']|masks['lunar_legs']),('Summer Sunset skin only',masks['sunset']),('Socialite skin only',masks['socialite_top']|masks['socialite_legs']),('Viera racial skin only',masks['viera_top']|masks['viera_legs']),('Stock skin baseline',baseline),('Stock + all requested donors',combined)]
    for i,(title,coverage_mask) in enumerate(panels):
        rgb=np.full((1024,1024,3),[24,33,41],np.uint8);rgb[target]=[209,122,87];rgb[target&coverage_mask]=[94,189,180]
        layer=Image.fromarray(rgb).resize((700,700));ld=ImageDraw.Draw(layer)
        for e in edges(af['uv']):ld.line([tuple(q*700) for q in e],fill='#49616a')
        x=i%3*800+50;y=i//3*790+55;im.paste(layer,(x,y));draw.text((x,y-38),title,font=font,fill='white')
    draw.text((25,1605),'Teal: native skin UV addresses available   Orange: no native skin triangles from this selection   2B excluded.',font=font,fill='white');im.save(out/'requested-skin-uv-coverage.png')
    # Put the actual donor UVs over the shared skin atlas, without claiming
    # absent equipment geometry is absent artwork.
    tex=Image.open('outputs/bibo-texture-pair-inspection/detailed-bibo-base.png').convert('RGB');im=Image.new('RGB',(2400,900),'#182129');draw=ImageDraw.Draw(im)
    colors=['#61d8ff','#f7b867','#ee86bc','#7ce3ba'];names=[('Lunar Summer', ['lunar_top','lunar_legs']),('Summer Sunset',['sunset']),('Far Eastern Socialite',['socialite_top','socialite_legs']),('Viera racial',['viera_top','viera_legs'])]
    for i,((title,keys),color) in enumerate(zip(names,colors)):
        layer=tex.resize((560,560));ld=ImageDraw.Draw(layer)
        for key in keys:
            for e in edges(sources[key]['uv']):ld.line([tuple(q*560) for q in e],fill=color,width=1)
        im.paste(layer,(i*600+20,65));draw.text((i*600+15,15),title,font=font,fill='white')
        total=sum(next(r['newUvPixelsBeyondStock'] for r in report if r['key']==k) for k in keys);draw.text((i*600+15,650),'Native skin UVs over Bibo skin',font=font,fill='white')
    draw.text((20,735),'The skin artwork includes the breast area in every panel. Wires show which UV addresses the outfit mesh supplies.',font=font,fill='white')
    draw.text((20,775),'Shared UV position is independent of the outfit-specific 3D body shape; correspondence still needs local checks.',font=font,fill='white');im.save(out/'requested-donor-uv-texture-overlay.png')
    im=Image.new('RGB',(1600,900),'#182129');draw=ImageDraw.Draw(im);reference=np.load('outputs/bra-postprocess-v5/body-fit-reference.npz');rv=reference['position'];rt=reference['triangles'];bounds=(-115,115,1130,1340);size=(800,760);scale=min(800/230,760/210)
    def xy(q):return 400+q[0]*scale,380-(q[1]-1235)*scale
    for col,key in enumerate(['lunar_top','sunset']):
        src=sources[key];layer=raster(rv[rt],'front',bounds,size,vertex_normals=reference['normal'])[0];layer=Image.blend(Image.new('RGB',size,'#182129'),layer,.5);ld=ImageDraw.Draw(layer)
        pair=paired[key];p=pair['stock'];q=pair['donor'];select=(abs(p[:,0])<110)&(p[:,1]>1140)&(p[:,1]<1330)&(p[:,2]>35)
        for i in np.flatnonzero(select):
            a=xy(p[i]);b=xy(q[i]);ld.line([a,b],fill='#e9d39a',width=1);ld.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline='#61d8ff',width=2);ld.ellipse((b[0]-2,b[1]-2,b[0]+2,b[1]+2),fill='#ffb768')
        im.paste(layer,(col*800,60));draw.text((col*800+15,15),src['name']+' / equal UV positions',font=font,fill='white')
    draw.text((15,850),'Cyan: native stock skin sample   Orange: donor location at exactly the same unfolded UV   No spatial fit.',font=font,fill='white');im.save(out/'summer-chest-same-uv-geometry-comparison.png')
    np.savez_compressed(out/'requested-donor-uv-arrays.npz',**{key+'_'+field:src[field] for key,src in sources.items() for field in ['p','uv']})
    result=dict(sources=report,coverage=coverage,twoBExcluded=True,scope='Read-only native skin UV donor investigation. Same-UV 3D distances compare shared exposed samples, not hidden geometry or a fitted body. UV footprint coverage is distinct from shared texture artwork, which is present under the outfit holes. Viera remains in its native race-specific shape. No working inputs edited.')
    (out/'requested-donor-report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':run()
