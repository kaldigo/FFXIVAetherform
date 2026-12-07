"""Compare every converted JxT layout/preset with the supplied source archives.

Cutouts are checked as RGBA artwork; baked skins are recomposed against the
source black/white pair or matching clean skin. Wolfy intentionally uses the
shared Kitty palette: validate source coverage, rather than restore its colours.
By default, audit AF body overlays on Bibo UVs. Other source layouts require
--all-layouts and are not release blockers for AF. Inputs are read only.
Decoded files and the detailed report go to --scratch.
"""
import argparse,hashlib,json,struct,sys,zipfile,zlib
from pathlib import Path
import numpy as np
from PIL import Image
from expand_catalogue import Reader,is_diffuse,pair_layers,match_skin_tone,separate
from test_shader_colours import Warp

CUTOUTS={
 'jxt-hocus-asym':'Hocus Asym Cutout (Bibo+).png',
 'jxt-hocus-sym':'Hocus Sym Cutout (Bibo+).png',
 'jxt-rosebud':'Rosebud_Bibo.png','jxt-tarot':'Tarot_Bibo.png',
 'jxt-candy-kitsune':'CandyKitsune_Cutout.png','jxt-magnolia':'Magnolia_BLACK.png',
 'jxt-starchild':'Starchild BIBO.png','jxt-starchild-tbse':'Starchild TBSE.png',
 'jxt-old-world':'Old World - Bibo.png','jxt-astro':'Astro_Bibo.png',
 'jxt-sun-tribe':'SunTribe_BiboCutout.png'}

def field(raw):
    if raw[3:4]==b'2':raw=raw[:3]+b'1'+raw[4:8]+zlib.decompress(raw[8:])
    w,h=struct.unpack_from('<HH',raw,4)
    return np.frombuffer(raw,np.uint8,offset=8).reshape((h,w) if raw[:3]==b'AFM' else (h,w,4))

def audit(args):
    sys.path.insert(0,str(args.converter.resolve()))
    from src.converters.tex_to_dds import write_dds_file
    args.scratch.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((args.conversion/'conversion-report.json').read_text(encoding='utf8'))
    class Source(Reader):
        def decode(self,data):
            cached=args.conversion/'decoded'/f'{hashlib.sha256(data).hexdigest()}-{self.size}.png'
            if cached.exists():return np.asarray(Image.open(cached).convert('RGBA')).copy()
            return super().decode(data)
    baselines={};bm=json.loads((args.bibo/'meta.json').read_text(encoding='utf-8-sig'))
    for group in bm.get('Groups',[]):
        for option in group.get('Options',[]):
            for game,local in option.get('Files',{}).items():
                if is_diffuse(game):baselines.setdefault(game,[]).append(args.bibo/local.replace('\\','/'))
    for path in (args.conversion/'native').glob('chara/**/*.tex'):
        game=path.relative_to(args.conversion/'native').as_posix()
        baselines.setdefault(game,[]).append(path);baselines.setdefault(game.replace('_base.tex','_d.tex'),[]).append(path)
    def clean_for(reader,game,painted):
        paths=baselines.get(game,[])
        if not paths and game.startswith('chara/bibo/'):
            race=Path(game).stem.split('_')[0];race={'midlander':'mid','highlander':'high'}.get(race,race)
            paths=baselines.get('chara/bibo_'+race+'_base.tex',[])
        if not paths:paths=baselines.get('chara/bibo_mid_base.tex',[])
        best=None;score=float('inf');selected=None
        for path in dict.fromkeys(paths):
            if not path.exists():continue
            candidate=reader.decode(path.read_bytes());delta=np.abs(candidate[::8,::8,:3].astype(float)-painted[::8,::8,:3]).mean(axis=2)
            value=float(np.quantile(delta,.30)+np.median(delta))
            if value<score:best=candidate;score=value;selected=path
        if best is None:raise ValueError('No clean source for '+game)
        return best,str(selected),score
    report={'CatalogueSha256':hashlib.sha256(args.catalogue.read_bytes()).hexdigest(),'Scope':'all source layouts' if args.all_layouts else 'AF Bibo body overlays','Sources':[],'Checks':[],'Failures':[],'ExcludedDesigns':[]}
    with zipfile.ZipFile(args.catalogue) as pack:
        m=json.loads(pack.read('appearance.json'));definitions={d['Id']:d for d in m['Overlays']}
        for source in receipt['Sources']:
            path=args.inputs/source['File'];actual=hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual==source['SHA256'], 'Original archive differs: '+str(path)
            report['Sources'].append({'File':source['File'],'SHA256':actual})
        for design in receipt['Designs']:
            id=design['Id'];definition=definitions[id]
            if not args.all_layouts and not any(route.startswith('chara/bibo') for route in definition['DiffuseMasks']):
                report['ExcludedDesigns'].append(id);continue
            reader=Source(args.inputs/design['Source'],design['Member'],args.scratch,2048)
            groups=None
            if id=='jxt-yucca':
                groups=[next(g for g in reader.groups if g['Name']=='Marking Color')];presets={o['Name']:o['Files'] for o in groups[0]['Options']}
            elif id.startswith('jxt-wolfy'):
                groups=[reader.groups[1 if id.endswith('-no-collarbone') else 0]];presets={o['Name']:o['Files'] for o in groups[0]['Options'] if o.get('Files')}
            elif id=='jxt-magnolia':groups=reader.groups[:2];presets={g['Name']:reader.routes([g]) for g in groups}
            elif id=='jxt-sun-tribe-hrothgals':
                groups=[next(g for g in reader.groups if g['Name']=='Tattoo Coloring')];presets={o['Name']:o['Files'] for o in groups[0]['Options']}
            else:
                if id.startswith('jxt-xbound'):groups=[reader.groups[1]] if id.endswith('-no-arm-line') else [reader.groups[0],reader.groups[2]]
                presets={'Original':reader.routes(groups)}
            routes=reader.routes(groups);checked=set()
            for route,maskpath in definition['DiffuseMasks'].items():
                if not args.all_layouts and not route.startswith('chara/bibo'):continue
                assert route in routes,(id,route,'not in original mod')
                local=routes[route]
                if id.startswith('jxt-wolfy'):
                    black=reader.texture(presets['Black'].get(route,local));white=reader.texture(presets['White'].get(route,local));expected,_=pair_layers(black,white)
                    actual=field(pack.read(maskpath))/255
                    error=np.abs(actual-expected)*255
                    row={'Id':id,'Preset':'Shared Kitty coverage','Route':route,'Kind':'source black/white coverage','MaxByteError':float(error.max()),'MeanByteError':float(error.mean())}
                    report['Checks'].append(row)
                    if np.quantile(error,.9999)>3:report['Failures'].append(row)
                    continue
                for label,files in presets.items():
                    palette=definition.get('PaletteImages',{}).get(label,{}).get(route)
                    if not palette:report['Failures'].append({'Id':id,'Preset':label,'Route':route,'Error':'Missing original palette'});continue
                    coverage=definition.get('PresetMasks',{}).get(route,{}).get(label,maskpath)
                    # Reused routes are still listed, but do expensive comparisons
                    # once per identical source/art/mask/layout combination.
                    signature=(files.get(route,local),palette,coverage,'bibo' if route.startswith('chara/bibo') else route)
                    if signature in checked:report['Checks'].append({'Id':id,'Preset':label,'Route':route,'Reused':True});continue
                    checked.add(signature)
                    art=field(pack.read(palette));alpha=field(pack.read(coverage))/255;h,w=alpha.shape;reader.size=w
                    assert h==w, 'Source overlay grid is expected to be square'
                    cutout=CUTOUTS.get(id) if route.startswith('chara/bibo') or id.endswith('-tbse') and route.endswith('_b_d.tex') else None
                    if id=='jxt-hocus-sym' and '/obj/body/' in route:cutout='Hocus Cutout (Gen2_MatA_Vanilla).png'
                    if id.startswith('jxt-xbound'):cutout='XBound + Arm Line (Mat B - Bibo).png' if route.startswith('chara/bibo') else 'XBound + Arm Line (Mat A - Gen2).png'
                    clean=None;baseline=None
                    if cutout:
                        expected_art=reader.image(cutout,allow_opaque=True)
                        if id.startswith('jxt-xbound'):
                            if expected_art[:,:,3].min()==255:
                                baseline_image,_,_=clean_for(reader,'chara/human/c0201/obj/body/b0001/texture/c0201b0001_base.tex',expected_art)
                                expected_art=separate(expected_art,match_skin_tone(expected_art,baseline_image))
                            if id.endswith('-no-arm-line'):
                                original=reader.texture(reader.routes([reader.groups[0]])[route]);painted=reader.texture(files.get(route,local))
                                difference=np.abs(original[:,:,:3].astype(np.int16)-painted[:,:,:3].astype(np.int16)).max(axis=2);expected_art[difference>2,3]=0
                        if label in ['Black','White']:expected_art[:,:,:3]=0 if label=='Black' else 255
                        # RGB in transparent pixels is deliberately unspecified.
                        delta=np.abs(art.astype(float)-expected_art);delta[expected_art[:,:,3]==0,:3]=0
                        error=np.maximum(delta[:,:,:3].max(axis=2),np.abs(alpha*255-expected_art[:,:,3]));kind='original RGBA cutout'
                        clean=np.full((h,w,3),.65);painted=clean*(1-expected_art[:,:,3:4]/255)+expected_art[:,:,:3]/255*expected_art[:,:,3:4]/255
                    else:
                        painted=reader.texture(files.get(route,local))
                        if id=='jxt-yucca':
                            black=reader.texture(presets['Black'].get(route,local));white=reader.texture(presets['White'].get(route,local));_,clean=pair_layers(black,white);baseline='source Black/White pair'
                        else:
                            clean,baseline,score=clean_for(reader,route,painted);clean=clean[:,:,:3]/255
                        painted=painted[:,:,:3]/255
                        result=clean*(1-alpha[:,:,None])+art[:,:,:3]/255*alpha[:,:,None]
                        error=np.abs(result-painted).max(axis=2)*255;kind='original painted diffuse'
                    indices=np.flatnonzero(alpha.ravel()>.05)
                    if len(indices)>257:indices=indices[np.linspace(0,len(indices)-1,257,dtype=int)]
                    if len(indices):
                        base=np.ones((len(indices),4),np.float32);base[:,:3]=clean.reshape(-1,3)[indices];masks=np.zeros_like(base);masks[:,0]=alpha.ravel()[indices]
                        palettes=[np.zeros_like(base) for _ in range(4)];palettes[0][:,:3]=art[:,:,:3].reshape(-1,3)[indices]/255;palettes[0][:,3]=1
                        mat=np.zeros((30,4),np.float32);mat[26:,3]=-1;mat[26,3]=3
                        gpu=Warp()
                        try:actual_gpu=gpu.evaluate(True,base,masks,palettes,mat,np.zeros((7,4)),base)
                        finally:gpu.close()
                        expected_gpu=base[:,:3]*(1-masks[:,:1])+palettes[0][:,:3]*masks[:,:1]
                        np.testing.assert_allclose(actual_gpu,expected_gpu,atol=2e-6,rtol=0)
                    row={'Id':id,'Preset':label,'Route':route,'Kind':kind,'Pixels':w*h,'MaxByteError':float(error.max()),'P9999ByteError':float(np.quantile(error,.9999)),'MeanByteError':float(error.mean()),'GpuSamples':len(indices)}
                    if baseline:row['Baseline']=baseline
                    report['Checks'].append(row)
                    if error.max()>3.1:report['Failures'].append(row)
            print(id+': '+str(sum(c['Id']==id for c in report['Checks']))+' source routes/presets checked',flush=True)
            (args.scratch/'source-audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(f"Verified {len(report['Sources'])} original archives, {len(report['Checks'])} route/preset checks; {len(report['Failures'])} discrepancies.")
    if report['Failures']:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['catalogue','inputs','conversion','bibo','converter','scratch']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--all-layouts',action='store_true')
    audit(p.parse_args())
