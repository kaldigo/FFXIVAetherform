"""Compare shared breast texture coordinates independently of outfit skin coverage."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from compare_vanilla_bibo_uv import edges


def run():
    out=Path('outputs/shared-breast-atlas');out.mkdir(exist_ok=True)
    source=Path('outputs/bibo-texture-pair-inspection');a=Image.open(source/'detailed-vanilla-base.png').convert('RGB');b=Image.open(source/'detailed-bibo-base.png').convert('RGB')
    converted=Image.new('RGB',b.size);converted.paste(a.transpose(Image.Transpose.FLIP_LEFT_RIGHT),(0,0));converted.paste(a,(a.width,0))
    d=np.load('outputs/af-rear-cleft-v3/af-fitting-reference.npz');p=d['position'][d['triangles']].mean(1);selected=(abs(p[:,0])<105)&(p[:,1]>1190)&(p[:,1]<1310)&(p[:,2]>65);uv=d['uv'][selected]
    mask=Image.new('1',b.size);md=ImageDraw.Draw(mask)
    for tri in uv:md.polygon([tuple(q*np.array(b.size)) for q in tri],fill=1)
    valid=np.asarray(mask,dtype=bool);delta=abs(np.asarray(converted).astype(float)-np.asarray(b).astype(float));errors=delta[valid]
    lo=np.array([.34,.09]);hi=np.array([.66,.24]);crop=tuple((np.r_[lo*np.array(b.size),hi*np.array(b.size)]).astype(int))
    im=Image.new('RGB',(2100,470),'#182129');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for col,(title,img) in enumerate([('Vanilla skin / unfolded atlas',converted),('Bibo skin / same atlas coordinates',b),('50/50 overlay + AF breast UVs',Image.blend(converted,b,.5))]):
        layer=img.crop(crop).resize((660,310));ld=ImageDraw.Draw(layer)
        if col==2:
            for e in edges(uv):ld.line([tuple((q-lo)/(hi-lo)*[660,310]) for q in e],fill='#61d8ff',width=1)
        im.paste(layer,(col*700+20,65));draw.text((col*700+15,15),title,font=font,fill='white')
    draw.text((20,405),'The breast artwork exists in both layouts. Outfit skin triangles are not required to compare these atlas pixels.',font=font,fill='white')
    draw.text((20,440),'Only the known half-width/mirror conversion is applied; no image registration, mesh edits or point changes.',font=font,fill='white');im.save(out/'shared-breast-texture-overlay.png')
    report=dict(breastUvTriangles=int(selected.sum()),comparedPixels=int(valid.sum()),rgbMeanAbsoluteByteError=float(errors.mean()),rgb95PercentileAbsoluteByteError=float(np.percentile(errors,95)),rgbExactPixelFraction=float(np.all(errors==0,axis=1).mean()),interpretation='Shared texture atlas test, not native skin triangle coverage. The breast texture region is present in both images. Texture matching does not require an exposed native mesh in the same area, although associating the shared coordinates with the cleaned cloth-derived source geometry remains a separate step.',filesChanged=False)
    (out/'shared-breast-atlas-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':run()
