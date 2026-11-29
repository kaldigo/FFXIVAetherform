"""Show native skin coverage in the shared Bibo atlas without editing meshes."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from investigate_coatee import load_meshes
from compare_vanilla_bibo_uv import unfold,edges


def mask(uv,resolution=1024):
    im=Image.new('1',(resolution,resolution));d=ImageDraw.Draw(im)
    for tri in uv:d.polygon([tuple(p*resolution) for p in tri],fill=1)
    return np.asarray(im,dtype=bool)


def run():
    out=Path('outputs/shared-uv-coverage');out.mkdir(exist_ok=True)
    af=np.load('outputs/af-rear-cleft-v3/af-fitting-reference.npz');target=mask(af['uv']);parts={g:mask(af['uv'][af['group']==g]) for g in ['top','legs']}
    paths={'stock_top':'../.work/uv-stock-lines-20261119/decoded/stock-top.json','stock_legs':'../.work/uv-stock-lines-20261119/decoded/stock-dwn.json','two_b':'../.work/resolver-representation-20261118/assets/c0201e0649_dwn.json','tanga':'outputs/tanga-investigation/decoded/c0201e0049_dwn.json','coatee':'../.work/morph-ten-review-20261120/assets/c0201e0038_top.json'}
    masks={};uvs={};sources={}
    for name,path in paths.items():
        s,meshes,_=load_meshes(path,1023);skin=[a for m,a in meshes if m['material'].endswith('b0001_a.mtrl')]
        if not skin:raise ValueError('No vanilla body skin: '+name)
        p=np.concatenate([a[0] for a in skin]);u=np.concatenate([a[2] for a in skin]);uvs[name]=unfold(u,p);masks[name]=mask(uvs[name]);sources[name]=dict(path=path,sourceSha256=s['sha256'],skinTriangles=len(p))
    baseline=masks['stock_top']|masks['stock_legs'];lower=baseline|masks['two_b']|masks['tanga'];combined=lower|masks['coatee']
    stages=[('Converted smallclothes skin',baseline),('+ native 2B and Summer Tanga skin',lower),('+ native Coatee skin',combined)]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);im=Image.new('RGB',(2250,900),'#182129');draw=ImageDraw.Draw(im);report=[]
    for col,(title,coverage) in enumerate(stages):
        rgb=np.full((1024,1024,3),[24,33,41],np.uint8);rgb[target]=[214,119,83];rgb[target&baseline]=[80,179,203];rgb[target&coverage&~baseline]=[107,207,148]
        layer=Image.fromarray(rgb).resize((700,700));ld=ImageDraw.Draw(layer)
        # Native AF UV edges locate the coloured coverage on the actual target.
        for e in edges(af['uv']):ld.line([tuple(q*700) for q in e],fill='#48636c',width=1)
        im.paste(layer,(col*750+25,80));draw.text((col*750+15,15),title,font=font,fill='white')
        covered=int((target&coverage).sum());total=int(target.sum());row=dict(stage=title,coveredUvAreaFraction=covered/total,missingUvAreaFraction=1-covered/total,parts={g:float((m&coverage).sum()/m.sum()) for g,m in parts.items()});report.append(row)
        draw.text((col*750+25,795),f'UV footprint covered: {100*covered/total:.1f}%',font=font,fill='white')
    draw.text((20,840),'Cyan: original skin + tool UV conversion   Green: added native outfit skin   Orange: no native skin coverage',font=font,fill='white')
    draw.text((20,873),'Coverage of AF UV footprint, not proof of anatomical alignment. No clothing UVs or inferred geometry counted.',font=font,fill='white');im.save(out/'shared-uv-coverage.png')
    a=Image.open('outputs/bibo-texture-pair-inspection/detailed-vanilla-base.png').convert('RGB');b=Image.open('outputs/bibo-texture-pair-inspection/detailed-bibo-base.png').convert('RGB');converted=Image.new('RGB',b.size);converted.paste(a.transpose(Image.Transpose.FLIP_LEFT_RIGHT),(0,0));converted.paste(a,(a.width,0))
    overlay=Image.blend(b,converted,.5);overlay.thumbnail((1000,1000));image=Image.new('RGB',(1100,1110),'#182129');image.paste(overlay,((1100-overlay.width)//2,60));d=ImageDraw.Draw(image)
    for name,color in [('stock_top','#61d8ff'),('stock_legs','#61d8ff'),('two_b','#7ce3ba'),('tanga','#7ce3ba'),('coatee','#7ce3ba')]:
        for e in edges(uvs[name]):d.line([(50+q[0]*1000,60+q[1]*1000) for q in e],fill=color,width=1)
    d.text((20,15),'50/50 skin texture overlay / converted vanilla and Bibo',font=font,fill='white');d.text((20,1070),'Cyan: stock skin UVs   Green: extra outfit skin UVs   Extra texture islands differ.',font=font,fill='white');image.save(out/'shared-skin-texture-uv-overlay.png')
    np.savez_compressed(out/'coverage-masks.npz',af=target,stock=baseline,lowerDonors=lower,allDonors=combined,**masks)
    r=dict(resolution=1024,coverage=report,sources=sources,interpretation='UV-area footprint only, with native vanilla skin transformed using the known mirrored-half rule. Does not establish a body morph or transfer UVs onto the reconstructed cloth-derived surface. Shared skin images provide the common atlas; missing source surface UVs remain explicitly unobserved.',filesUnchanged=True)
    (out/'coverage-report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':run()
