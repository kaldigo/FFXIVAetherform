"""Compare AF linked-colour output with the actual Aetherstripe 0.1.6 guide.

Uses its original HLSL and installed material/texture inputs, without modifying
that mod. Equal colour/skin/multiplier inputs isolate the colour result. This
is a controlled GPU comparison, not a claim of identical in-game lighting.
"""
import argparse,hashlib,json,struct,sys,zipfile,zlib
from pathlib import Path
import numpy as np
from PIL import Image
from build_assets import texture_paths
from test_shader_colours import Warp

def sha(data):return hashlib.sha256(data).hexdigest()
def check(args):
    args.scratch.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(args.converter.resolve()))
    from src.converters.tex_to_dds import write_dds_file
    def texture(raw):
        w,h=struct.unpack_from('<HH',raw,8)
        if struct.unpack_from('<I',raw,4)[0]==5200:
            offset=struct.unpack_from('<I',raw,28)[0] or 80
            return np.frombuffer(raw,np.uint8,offset=offset,count=w*h*4).reshape(h,w,4)[:,:,[2,1,0,3]].copy()
        name=sha(raw);tex=args.scratch/(name+'.tex');dds=tex.with_suffix('.dds')
        if not dds.exists():tex.write_bytes(raw);write_dds_file(str(tex),str(dds))
        return np.array(Image.open(dds).convert('RGBA'))
    metadata=json.loads((args.stripe/'meta.json').read_text(encoding='utf-8-sig'))
    option=next(o for g in metadata['Groups'] for o in g['Options'] if o['Name']=='Highlights')
    files={k:v.replace('\\','/') for k,v in option['Files'].items()}
    body_meta=json.loads((args.body/'meta.json').read_text(encoding='utf-8-sig'))
    body_file=body_meta['DefaultData']['Files']['chara/bibo_mid_base.tex'].replace('\\','/')
    body_raw=(args.body/body_file).read_bytes()
    reference_file=Path(__file__).parent/'reference/aetherstripe_linked_colour.hlsl'
    reference=reference_file.read_text().replace('nativeFaceColor','nativeColor')
    report=dict(Reference='Aetherstripe '+metadata['Version'],Method='Actual reference HLSL/textures; controlled equal colour, skin and material multiplier inputs; display RGB before scene lighting',ReferenceHlslSha256=sha(reference_file.read_bytes()),Checks=[])
    with zipfile.ZipFile(args.catalogue) as pack:
        manifest=json.loads(pack.read('appearance.json'));clan=next(d for d in manifest['Overlays'] if d['Id']=='clan-marks')
        for material,mask_path in clan['Masks'].items():
            old_mtrl=(args.stripe/files[material]).read_bytes();paths=texture_paths(old_mtrl)
            old_raw=(args.stripe/files[paths[0]]).read_bytes();old=texture(old_raw)
            current_raw=pack.read(manifest['CleanDiffuse'][material]) if '/face/' in material else body_raw
            current=texture(current_raw)
            raw=pack.read(mask_path)
            if raw[3:4]==b'2':raw=raw[:8]+zlib.decompress(raw[8:])
            w,h=struct.unpack_from('<HH',raw,4);alpha=np.frombuffer(raw,np.uint8,offset=8).reshape(h,w)/255
            if '/face/' in material:
                opacity_raw=(args.stripe/files[paths[2]]).read_bytes();old_alpha=texture(opacity_raw)[:,:,3]/255
            else:
                opacity_raw=(args.stripe/files[paths[1]]).read_bytes();normal=texture(opacity_raw);old_alpha=normal[:,:,3]/255*(1-normal[:,:,2]/255)
            assert current.shape==old.shape and current.shape[:2]==alpha.shape
            points=np.flatnonzero(alpha.ravel()>.2);points=points[np.linspace(0,len(points)-1,128,dtype=int)]
            ref_base=np.ones((len(points),4),np.float32);ref_base[:,:3]=old[:,:,:3].reshape(-1,3)[points]/255
            af_base=ref_base.copy();af_base[:,:3]=current[:,:,:3].reshape(-1,3)[points]/255
            ref_masks=np.zeros_like(ref_base);ref_masks[:,3]=old_alpha.ravel()[points]
            af_masks=np.zeros_like(ref_base);af_masks[:,0]=alpha.ravel()[points]
            palettes=[np.zeros_like(ref_base) for _ in range(4)]
            mat=np.zeros((30,4),np.float32);mat[0]=1;mat[26:,3]=-1;mat[26,0]=2;mat[26,3]=2
            errors=[]
            for pink in [[.6,.28,.46],[.3,.22,.26],[.8,.65,.72]]:
                custom=np.zeros((7,4),np.float32);custom[3,:3]=pink
                for skin in [[.85,.65,.55],[.45,.28,.2]]:
                    ref_native=ref_base.copy();ref_native[:,:3]=ref_base[:,:3]**2*np.array(skin)
                    af_native=af_base.copy();af_native[:,:3]=af_base[:,:3]**2*np.array(skin)
                    gpu=Warp()
                    try:
                        expected=gpu.evaluate(True,ref_base,ref_masks,palettes,mat,custom,ref_native,source_override=reference)
                        actual=gpu.evaluate(False,af_base,af_masks,palettes,mat,custom,af_native)
                    finally:gpu.close()
                    errors.append(np.abs(np.sqrt(np.maximum(actual,0))-np.sqrt(np.maximum(expected,0)))*255)
            errors=np.concatenate(errors)
            row=dict(Material=material,ReferenceMaterialSha256=sha(old_mtrl),ReferenceDiffuseSha256=sha(old_raw),ReferenceOpacitySha256=sha(opacity_raw),CurrentDiffuseSha256=sha(current_raw),Samples=len(points),Cases=6,Pixels=[[int(v) for v in old[:,:,:3].reshape(-1,3)[index]]+[int(v) for v in current[:,:,:3].reshape(-1,3)[index]]+[float(old_alpha.ravel()[index]),float(alpha.ravel()[index])] for index in points],MeanDisplayByteError=float(errors.mean()),MaxDisplayByteError=float(errors.max()))
            report['Checks'].append(row);print(material.split('/material/')[0]+f": mean RGB error {errors.mean():.3f}/255",flush=True)
            assert errors.mean()<2.5,row
    args.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['catalogue','stripe','body','converter','scratch','report']:p.add_argument('--'+name,type=Path,required=True)
    check(p.parse_args())
