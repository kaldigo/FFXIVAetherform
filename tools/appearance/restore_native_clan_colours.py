"""Recover vanilla per-pixel face colour instead of an averaged colour swatch.

Read native game textures only. Keep Hair/Highlights bindings/coverage and body
art unchanged; restore native unmarked face skin rather than the smoothed base.
Corresponding vanilla face presets are
Sun Dark=2, Sun Light=3/4, Moon Two-tone=101, Moon Light=102/104, Moon Muted=103.
"""
import argparse,hashlib,json,struct,sys,zipfile,zlib
from pathlib import Path
import numpy as np
from PIL import Image
from expand_catalogue import with_coverage
from test_shader_colours import Warp

MATCHES={2:'Sun Dark',3:'Sun Light',4:'Sun Light',101:'Moon Two-tone',102:'Moon Light',103:'Moon Muted',104:'Moon Light'}
def sha(data):return hashlib.sha256(data).hexdigest()
def field(data):
    if data[3:4]==b'2':data=data[:3]+b'1'+data[4:8]+zlib.decompress(data[8:])
    w,h=struct.unpack_from('<HH',data,4)
    return np.frombuffer(data,np.uint8,offset=8).reshape((h,w) if data[:3]==b'AFM' else (h,w,4))
def binary(magic,array):
    return magic+struct.pack('<HH',array.shape[1],array.shape[0])+zlib.compress(array.tobytes(),9)
def texture(rgba):
    h,w=rgba.shape[:2];width,height=w,h;payload=bytearray(80);offsets=[]
    while True:
        offsets.append(len(payload));payload.extend(rgba[:,:,[2,1,0,3]].tobytes())
        if w==1 and h==1:break
        w,h=max(1,w//2),max(1,h//2)
        rgba=np.asarray(Image.merge('RGBA',tuple(c.resize((w,h),Image.Resampling.BOX) for c in Image.fromarray(rgba).split())))
    struct.pack_into('<II4H',payload,0,0x800000,5200,width,height,1,len(offsets))
    struct.pack_into('<II',payload,20,min(1,len(offsets)-1),min(2,len(offsets)-1))
    for i,offset in enumerate(offsets):struct.pack_into('<I',payload,28+4*i,offset)
    return bytes(payload)

def restore(args):
    sys.path.insert(0,str(args.converter.resolve()))
    from src.converters.tex_to_dds import write_dds_file
    args.scratch.mkdir(parents=True,exist_ok=True)
    def decode(data,name,size=None):
        tex=args.scratch/(name+'.tex');dds=tex.with_suffix('.dds');tex.write_bytes(data);write_dds_file(str(tex),str(dds))
        image=Image.open(dds).convert('RGBA')
        if size and image.size!=size:
            # Vanilla samples the 256x512 atlas with bilinear filtering. Preserve
            # those samples at the existing marking grid, rather than smoothing
            # or flattening the stripes to a median colour.
            image=Image.merge('RGBA',tuple(c.resize(size,Image.Resampling.BILINEAR) for c in image.split()))
        return np.array(image)
    changes={};checks=[]
    with zipfile.ZipFile(args.catalogue) as original:
        manifest=json.loads(original.read('appearance.json'));clan=next(d for d in manifest['Overlays'] if d['Id']=='clan-marks')
        def add(data,suffix):
            name='data/'+sha(data)+suffix;changes[name]=data;manifest['Hashes'][name]=sha(data);return name
        for face,preset in MATCHES.items():
            material=f'chara/human/c0801/obj/face/f{face:04}/material/mt_c0801f{face:04}_fac_a.mtrl'
            mask=field(original.read(clan['Masks'][material]));h,w=mask.shape;support=mask>0
            original_clean=manifest.setdefault('NativeClanCleanSources',{}).setdefault(material,manifest['CleanDiffuse'][material])
            clean_bytes=original.read(original_clean);clean=decode(clean_bytes,f'clean-{face}')
            native_path=args.native/f'chara/human/c0801/obj/face/f{face:04}/texture/c0801f{face:04}_fac_base.tex'
            native_bytes=native_path.read_bytes();native=decode(native_bytes,f'native-{face}',(w,h))
            # Preserve the game's unmarked skin, freckles and alpha instead of
            # replacing the entire face with the smoothed clanless resource.
            marked=np.array(Image.open(args.marked/f'c0801f{face:04}_fac_base - smooth.png').convert('RGBA'))
            delta=marked[:,:,:3].astype(float)-clean[:,:,:3]
            offset=np.median(delta[~support],axis=0)
            native_clean=native.copy()
            native_clean[support,:3]=np.uint8(np.clip(np.rint(native[support,:3].astype(float)-delta[support]+offset),0,255))
            assert np.array_equal(native_clean[~support],native[~support])
            clean=native_clean
            manifest['CleanDiffuse'][material]=add(texture(clean),'.tex')
            background=np.flatnonzero((~support).ravel());background=background[np.linspace(0,len(background)-1,64,dtype=int)]
            target=clean.copy();target[support,:3]=native[support,:3]
            art=with_coverage(target,clean[:,:,:3].astype(np.float32)/255,mask.astype(np.float32)/255)
            palette=add(binary(b'AFI2',art),'.afimage');coverage=add(binary(b'AFM2',art[:,:,3]),'.afmask')
            clan.setdefault('PaletteImages',{}).setdefault(preset,{})[material]=palette
            clan.setdefault('PresetMasks',{}).setdefault(material,{})[preset]=coverage
            alpha=art[:,:,3:4].astype(float)/255
            # Include the actual runtime BGRA8 premultiplication/quantization.
            premultiplied=np.floor(art[:,:,:3].astype(float)*alpha+.5)/255
            recovered=premultiplied/np.maximum(alpha,1e-8)
            result=clean[:,:,:3]/255*(1-alpha)+recovered*alpha
            error=np.abs(result*255-target[:,:,:3]);assert error.max()<=2.1,(face,error.max())
            assert not np.any(art[:,:,3][~support]), 'Colour spilled outside the original marking support'
            points=np.flatnonzero(support.ravel());points=points[np.linspace(0,len(points)-1,64,dtype=int)]
            n=len(points);base=np.ones((n,4),np.float32);base[:,:3]=clean[:,:,:3].reshape(-1,3)[points]/255
            masks=np.zeros_like(base);masks[:,0]=alpha.reshape(-1)[points]
            palettes=[np.zeros_like(base) for _ in range(4)];palettes[0][:,:3]=premultiplied.reshape(-1,3)[points];palettes[0][:,3]=alpha.reshape(-1)[points]
            mat=np.zeros((30,4),np.float32);mat[26:,3]=-1;mat[26,3]=3
            gpu=Warp()
            try:actual=gpu.evaluate(True,base,masks,palettes,mat,np.zeros((7,4)),base)
            finally:gpu.close()
            np.testing.assert_allclose(actual,result.reshape(-1,3)[points],atol=2e-6,rtol=0)
            checks.append(dict(Face=face,Preset=preset,Material=material,NativeSha256=sha(native_bytes),Clean=manifest['CleanDiffuse'][material],Palette=palette,Mask=coverage,Pixels=int(support.sum()),MaxByteError=float(error[support].max()),MeanByteError=float(error[support].mean()),BackgroundSamples=[[int(index),*map(int,native.reshape(-1,4)[index])] for index in background],Samples=[[int(index),*map(int,native[:,:,:3].reshape(-1,3)[index])] for index in points]))
            print(f'{preset} / face {face}: native RGB recovered, maximum {error[support].max():.3f}/255 error',flush=True)
        temporary=args.catalogue.with_suffix('.native-colours.zip')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as output:
            for entry in original.infolist():
                if entry.filename!='appearance.json':output.writestr(entry,original.read(entry.filename))
            for name,data in changes.items():
                if name not in original.namelist():output.writestr(name,data)
            output.writestr('appearance.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(temporary) as check:assert check.testzip() is None
    temporary.replace(args.catalogue)
    report=dict(Reference='Native game diffuse, bilinear samples; corresponding face presets',Checks=checks)
    args.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['catalogue','native','marked','converter','scratch','report']:p.add_argument('--'+name,type=Path,required=True)
    restore(p.parse_args())
