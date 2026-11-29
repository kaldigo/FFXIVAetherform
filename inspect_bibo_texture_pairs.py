"""Compare Bibo-provided vanilla-layout and Bibo-layout skin images."""
import hashlib,io,json,struct
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def decode(path):
    raw=path.read_bytes();_,fmt,w,h,depth,mips=struct.unpack_from('<IIHHHH',raw);offset=struct.unpack_from('<I',raw,28)[0]
    header=[0]*31;header[0:7]=[124,0x81007,h,w,0,0,1];header[18:21]=[32,4,0];header[26]=0x1000
    if fmt==0x6432:
        header[20]=int.from_bytes(b'DX10','little');extra=struct.pack('<5I',98,3,0,1,0);length=((w+3)//4)*((h+3)//4)*16
    elif fmt==0x1450:
        header[20]=int.from_bytes(b'DXT1','little');extra=b'';length=((w+3)//4)*((h+3)//4)*8
    else:raise ValueError(f'Unsupported TEX format {fmt:x}')
    header[4]=length;payload=b'DDS '+struct.pack('<31I',*header)+extra+raw[offset:offset+length]
    image=Image.open(io.BytesIO(payload)).convert('RGBA');image.load()
    return image,dict(path=path.as_posix(),sha256=hashlib.sha256(raw).hexdigest(),format=hex(fmt),width=w,height=h,firstMipOffset=offset)


def run():
    root=Path('../.work/body-references/staged/Bibo+');out=Path('outputs/bibo-texture-pair-inspection');out.mkdir(exist_ok=True)
    group=json.loads((root/'group_007_midlander, elezen, miqo - skin detail.json').read_text());report=[]
    for option in group['Options']:
        files=option['Files'];label=option['Name'].lower()
        for typ in ['base','norm']:
            paths=[root/files[next(k for k in files if k.endswith('/c0201b0001_'+typ+'.tex'))].replace('\\','/'),root/files['chara/bibo_mid_'+typ+'.tex'].replace('\\','/')]
            a,ar=decode(paths[0]);b,br=decode(paths[1]);a.save(out/(label+'-vanilla-'+typ+'.png'));b.save(out/(label+'-bibo-'+typ+'.png'))
            v=np.asarray(a).astype(float);q=np.asarray(b).astype(float);assert q.shape[0]==v.shape[0] and q.shape[1]==v.shape[1]*2
            matches=[]
            for side,half in [('left',q[:,:q.shape[1]//2]),('right',q[:,q.shape[1]//2:])]:
                for flip in [False,True]:
                    candidate=half[:,::-1] if flip else half;delta=abs(candidate-v)
                    matches.append(dict(side=side,flipU=flip,rgbMeanAbsoluteByteError=float(delta[...,:3].mean()),rgbaExactPixelFraction=float(np.all(delta==0,axis=-1).mean())))
            best=min(matches,key=lambda x:x['rgbMeanAbsoluteByteError']);report.append(dict(option=option['Name'],type=typ,vanilla=ar,bibo=br,comparisons=matches,best=best))
            if option['Name']=='Detailed' and typ=='base':
                im=Image.new('RGB',(1500,900),'#182129');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
                for i,(image,title) in enumerate([(a,'Vanilla-layout skin'),(b,'Bibo-layout skin'),(b.crop((b.width//2,0,b.width,b.height)),'Bibo right half / same scale as vanilla')]):
                    thumb=image.convert('RGB');thumb.thumbnail((480,800));im.paste(thumb,(i*500+(500-thumb.width)//2,55));draw.text((i*500+10,12),title,font=font,fill='white')
                draw.text((15,865),'Same installed Bibo Detailed option. Decoded first mip; original source files unchanged.',font=font,fill='white');im.save(out/'bibo-vanilla-skin-texture-comparison.png')
    (out/'texture-pair-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([dict(option=r['option'],type=r['type'],best=r['best']) for r in report],indent=2))


if __name__=='__main__':run()
