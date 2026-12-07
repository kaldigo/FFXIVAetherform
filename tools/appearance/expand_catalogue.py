"""Convert supplied JxT artwork to skin-independent shader masks and palettes.

Archives are read as data, never executed or installed. Explicit transparent
cutouts take precedence; paired black/white art removes the shared skin exactly.
Single baked diffuse maps are separated against the closest supplied clean skin.
"""
import argparse,hashlib,io,json,re,struct,sys,zipfile,shutil
from collections.abc import MutableMapping
from pathlib import Path
import numpy as np
from PIL import Image
from build_shader import build

class BlobStore(MutableMapping):
    def __init__(self,root):self.root=root;self.paths={};root.mkdir(parents=True,exist_ok=True)
    def __getitem__(self,key):return self.paths[key].read_bytes()
    def __setitem__(self,key,value):
        assert not Path(key).is_absolute() and '..' not in Path(key).parts
        path=self.root/key;path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists() or path.stat().st_size!=len(value) or not key.startswith('data/'):path.write_bytes(value)
        self.paths[key]=path
    def __delitem__(self,key):del self.paths[key]
    def __iter__(self):return iter(self.paths)
    def __len__(self):return len(self.paths)

def sha(b):return hashlib.sha256(b).hexdigest()
def png_array(data,size):
    im=Image.open(io.BytesIO(data)).convert('RGBA')
    if im.size!=(size,size):im=Image.merge('RGBA',tuple(c.resize((size,size),Image.Resampling.LANCZOS) for c in im.split()))
    return np.asarray(im).copy()

class Reader:
    def __init__(self,path,member,scratch,size):
        self.path=path;self.outer=zipfile.ZipFile(path);self.member=member
        self.z=zipfile.ZipFile(io.BytesIO(self.outer.read(member))) if member else self.outer
        self.lookup={n.replace('\\','/').lower():n for n in self.z.namelist()};self.scratch=scratch;self.size=size
        self.meta=json.loads(self.raw('meta.json'))
        self.groups=self.meta.get('Groups',[])+[json.loads(self.z.read(n)) for n in self.z.namelist() if n.startswith('group_') and n.endswith('.json')]
        self.default=self.meta.get('DefaultData',{})
        for name in ['default_mod.json','default.json']:
            if name in self.lookup:self.default=json.loads(self.raw(name));break
    def raw(self,name):return self.z.read(self.lookup[name.replace('\\','/').lower()])
    def decode(self,data):
        digest=sha(data);cached=self.scratch/'decoded'/f'{digest}-{self.size}.png'
        if cached.exists():return np.asarray(Image.open(cached).convert('RGBA')).copy()
        folder=self.scratch/'decoded';folder.mkdir(parents=True,exist_ok=True);tex=folder/f'{digest}.tex';dds=folder/f'{digest}.dds'
        tex.write_bytes(data)
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'TextureUpdates/vendor/ffxiv-tex-converter'))
        from src.converters.tex_to_dds import write_dds_file
        write_dds_file(str(tex),str(dds));a=png_array(dds.read_bytes(),self.size);Image.fromarray(a).save(cached);return a
    def texture(self,name):return self.decode(self.raw(name))
    def image(self,name,allow_opaque=False):
        matches=[p for p in self.outer.namelist() if p.endswith(name)]
        assert len(matches)==1,(self.path,name,matches)
        a=png_array(self.outer.read(matches[0]),self.size)
        assert allow_opaque or np.min(a[:,:,3])==0 and np.max(a[:,:,3])>0,('Expected transparent artwork',name)
        return a
    def routes(self,groups=None):
        result=dict(self.default.get('Files',{}))
        for group in self.groups if groups is None else groups:
            for option in group.get('Options',[]):
                for game,local in option.get('Files',{}).items():
                    if is_diffuse(game) and game not in result:result[game]=local
        return {g:l for g,l in result.items() if is_diffuse(g)}

def is_diffuse(path):return path.endswith(('_base.tex','_d.tex')) and ('bibo' in path or '/obj/body/' in path)
def rgba(ink,alpha):
    out=np.dstack((np.uint8(np.clip(ink*255+.5,0,255)),np.uint8(np.clip(alpha*255+.5,0,255))))
    out[out[:,:,3]==0,:3]=0;return out

def separate(painted,clean):
    """Minimum-coverage bounded alpha decomposition; recomposes the source RGB."""
    p=painted[:,:,:3].astype(np.float32)/255;c=clean[:,:,:3].astype(np.float32)/255
    delta=p-c
    amount=np.max(np.where(delta>=0,delta/np.maximum(1-c,1/255),-delta/np.maximum(c,1/255)),axis=2)
    amount[np.max(np.abs(delta),axis=2)<=2/255]=0
    a=np.clip(amount,0,1);ink=np.clip((p-c*(1-a[:,:,None]))/np.maximum(a[:,:,None],1/255),0,1)
    reconstructed=c*(1-a[:,:,None])+ink*a[:,:,None]
    assert np.max(np.abs(reconstructed-p))<=3/255
    return rgba(ink,a)

def match_skin_tone(painted,clean):
    p=painted[:,:,:3].astype(np.float32)/255;c=clean[:,:,:3].astype(np.float32)/255
    # Warm, non-black/non-white skin samples exclude this artwork's neutral inks.
    mask=(p[:,:,0]>p[:,:,1]+.018)&(p[:,:,0]>p[:,:,2]+.035)&(p.mean(axis=2)>.25)&(c.mean(axis=2)>.25)
    yy,xx=np.where(mask);step=max(1,len(yy)//20000);yy=yy[::step];xx=xx[::step]
    if len(yy)<64:return clean
    result=c.copy()
    for channel in range(3):
        x=c[yy,xx,channel];y=p[yy,xx,channel];matrix=np.column_stack((x*x,x,np.ones(len(x))))
        keep=np.ones(len(x),bool)
        for _ in range(4):
            fit=np.linalg.lstsq(matrix[keep],y[keep],rcond=None)[0];error=np.abs(matrix@fit-y);keep=error<=max(.008,float(np.quantile(error,.8)))
        z=c[:,:,channel];result[:,:,channel]=np.clip(fit[0]*z*z+fit[1]*z+fit[2],0,1)
    out=clean.copy();out[:,:,:3]=np.uint8(result*255+.5);return out

def pair_layers(black,white):
    b=black[:,:,:3].astype(np.float32)/255;w=white[:,:,:3].astype(np.float32)/255
    a=np.clip(np.median(w-b,axis=2),0,1);a[np.max(np.abs(w-b),axis=2)<=2/255]=0
    clean=np.clip(b/np.maximum(1-a[:,:,None],1/255),0,1)
    return a,clean

def with_coverage(painted,clean,alpha):
    p=painted[:,:,:3].astype(np.float32)/255
    delta=p-clean
    extra=np.max(np.where(delta>=0,delta/np.maximum(1-clean,1/255),-delta/np.maximum(clean,1/255)),axis=2)
    extra[np.max(np.abs(delta),axis=2)<=2/255]=0
    alpha=np.maximum(alpha,np.clip(extra,0,1))
    ink=np.clip((p-clean*(1-alpha[:,:,None]))/np.maximum(alpha[:,:,None],1/255),0,1)
    return rgba(ink,alpha)

def colour_model(art,max_channels=4):
    """Find up to four distinct inks; antialiasing stays in the alpha mask."""
    pixels=art[:,:,:3][art[:,:,3]>160].astype(np.float32)/255
    if len(pixels)==0:pixels=art[:,:,:3][art[:,:,3]>0].astype(np.float32)/255
    if len(pixels)>8000:pixels=pixels[::max(1,len(pixels)//8000)]
    centers=[np.median(pixels,axis=0)]
    for _ in range(max_channels-1):
        distance=np.min(np.sum((pixels[:,None,:]-np.array(centers)[None,:,:])**2,axis=2),axis=1)
        if np.quantile(distance,.997)<(.065**2):break
        centers.append(pixels[np.argmax(distance)])
        for _ in range(6):
            labels=np.argmin(np.sum((pixels[:,None,:]-np.array(centers)[None,:,:])**2,axis=2),axis=1)
            centers=[np.mean(pixels[labels==i],axis=0) if np.any(labels==i) else c for i,c in enumerate(centers)]
    counts=np.bincount(np.argmin(np.sum((pixels[:,None,:]-np.array(centers)[None,:,:])**2,axis=2),axis=1),minlength=len(centers))
    centers=[c for i,c in enumerate(centers) if counts[i]>=max(2,len(pixels)*.002)]
    centers.sort(key=lambda c:float(c.mean()))
    return np.array(centers,dtype=np.float32)

def region_weights(art,centers):
    rgb=art[:,:,:3].astype(np.float32)/255;weights=np.zeros((*rgb.shape[:2],4),np.uint8)
    # Soft mixtures preserve colour transitions; presets retain the exact RGB field.
    for y in range(0,rgb.shape[0],64):
        strip=rgb[y:y+64];distance=np.sum((strip[:,:,None,:]-centers[None,None,:,:])**2,axis=3)
        nearest=np.argsort(distance,axis=2)[:,:,:min(2,len(centers))]
        if len(centers)==1:weights[y:y+64,:,0]=255;continue
        a=centers[nearest[:,:,0]];b=centers[nearest[:,:,1]];axis=b-a
        mix=np.clip(np.sum((strip-a)*axis,axis=2)/np.maximum(np.sum(axis*axis,axis=2),1e-8),0,1)
        for i in range(len(centers)):
            weights[y:y+64,:,i]=np.uint8(np.clip(((nearest[:,:,0]==i)*(1-mix)+(nearest[:,:,1]==i)*mix)*255+.5,0,255))
    weights[art[:,:,3]==0]=0
    return weights

def hexcolor(c):return '#'+''.join(f'{int(np.clip(v*255+.5,0,255)):02X}' for v in c)

def expand(args):
    scratch=args.scratch;scratch.mkdir(parents=True,exist_ok=True)
    # Baseline choices are data from the installed Bibo pack, not its current settings.
    bibo=args.bibo;bm=json.loads((bibo/'meta.json').read_text(encoding='utf-8-sig'))
    baseline_routes={};material_candidates=set()
    for group in bm.get('Groups',[]):
        for option in group.get('Options',[]):
            for game,local in option.get('Files',{}).items():
                if is_diffuse(game):baseline_routes.setdefault(game,[]).append(bibo/local.replace('\\','/'))
                if game.endswith('.mtrl') and '/obj/body/' in game:
                    from build_assets import material_shader
                    if material_shader((bibo/local.replace('\\','/')).read_bytes())=='skin.shpk':material_candidates.add(game)
    for native in (scratch/'native').glob('chara/**/*.tex'):
        relative=native.relative_to(scratch/'native').as_posix();baseline_routes.setdefault(relative,[]).append(native)
        baseline_routes.setdefault(relative.replace('_base.tex','_d.tex'),[]).append(native)
    baseline_pack=scratch/'base-appearance.zip'
    if not baseline_pack.exists():shutil.copyfile(args.catalogue,baseline_pack)
    with zipfile.ZipFile(baseline_pack) as original:
        manifest=json.loads(original.read('appearance.json'));assets=BlobStore(scratch/'blobs')
        for n in original.namelist():
            if n!='appearance.json':assets[n]=original.read(n)
    def add(data,suffix):name='data/'+sha(data)+suffix;assets[name]=data;return name
    def binary(magic,array):return magic+struct.pack('<HH',array.shape[1],array.shape[0])+array.tobytes()
    receipt=[];sources=[]
    cache_reader=None
    def image_asset(name):
        b=assets[name];w,h=struct.unpack_from('<HH',b,4);return np.frombuffer(b,dtype=np.uint8,offset=8).reshape(h,w,4)
    def clean_for(reader,game,painted):
        paths=baseline_routes.get(game,[])
        if not paths and game.startswith('chara/bibo/'):paths=baseline_routes.get('chara/bibo_'+{'midlander':'mid','highlander':'high'}.get(Path(game).stem.split('_')[0],Path(game).stem.split('_')[0])+'_base.tex',[])
        if not paths:paths=baseline_routes.get('chara/bibo_mid_base.tex',[])
        best=None;best_score=float('inf')
        sample=painted[::8,::8,:3].astype(np.float32)
        for path in dict.fromkeys(paths):
            if not path.exists():continue
            ref=reader.decode(path.read_bytes());difference=np.mean(np.abs(sample-ref[::8,::8,:3].astype(np.float32)),axis=2)
            score=float(np.quantile(difference,.30)+np.median(difference))
            if score<best_score:best,best_score=ref,score
        assert best is not None,('No clean baseline',game)
        return best,best_score
    def define(reader,id,name,presets,cutout=None,groups=None,pair=False,route_filter=None):
        checkpoint=scratch/'designs'/(id+'.json');fingerprint=sha(reader.path.read_bytes())+str(args.resolution)+'-conversion-v2'+('-explicit-cutout' if id.startswith('jxt-xbound') else '')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_text(encoding='utf8'))
            if saved['Fingerprint']==fingerprint and set(saved['Definition'].get('DiffuseMasks',{}))=={g for g in reader.routes(groups) if not route_filter or route_filter(g)}:
                definition=saved['Definition']
                def register(node):
                    if isinstance(node,dict):
                        for v in node.values():register(v)
                    elif isinstance(node,list):
                        for v in node:register(v)
                    elif isinstance(node,str) and node.startswith('data/'):
                        assert (assets.root/node).is_file();assets.paths[node]=assets.root/node
                register(definition);manifest['Overlays']=[d for d in manifest['Overlays'] if d['Id']!=id]+[definition];receipt.append(saved['Receipt'])
                print(name,': reused verified conversion inputs',flush=True);return
        routes=reader.routes(groups);routes={g:l for g,l in routes.items() if not route_filter or route_filter(g)}
        assert routes,(name,'no body textures')
        definition=dict(Id=id,Name=name,Method=1,Colors={},Masks={},DiffuseMasks={},TextureOptions={},PaletteImages={},CustomMasks={},ColorChannels=[],CustomDefaults=[],Author=reader.meta.get('Author','Juliet / Juliext (JxT)'),Website=reader.meta.get('Website','https://ko-fi.com/juliext'))
        artfiles={};models={};canonicals={};route_records=[];converted_routes={}
        cut=reader.image(cutout) if cutout else None
        for game,local in routes.items():
            role='bibo' if game.startswith('chara/bibo') else 'native'
            signature=(tuple((label,mapping.get(game,local).replace('\\','/')) for label,mapping in presets.items()),role,
                () if pair or cutout or id.startswith('jxt-xbound') else tuple(str(p) for p in baseline_routes.get(game,[])))
            if signature in converted_routes:
                previous=converted_routes[signature];definition['DiffuseMasks'][game]=definition['DiffuseMasks'][previous]
                definition.setdefault('PresetMasks',{})[game]=definition['PresetMasks'][previous].copy()
                artfiles[game]=artfiles[previous];models[game]=models[previous];canonicals[game]=canonicals[previous]
                print(' ',name,game,'reused identical artwork',flush=True);continue
            painted={label:reader.texture(mapping.get(game,local)) for label,mapping in presets.items()}
            route_cut=cut if game.startswith('chara/bibo') or id.endswith('-tbse') and game.endswith('_b_d.tex') else None
            if id=='jxt-hocus-sym' and '/obj/body/' in game:route_cut=reader.image('Hocus Cutout (Gen2_MatA_Vanilla).png')
            if id.startswith('jxt-xbound'):
                route_cut=reader.image('XBound + Arm Line (Mat B - Bibo).png' if game.startswith('chara/bibo') else 'XBound + Arm Line (Mat A - Gen2).png',allow_opaque=True)
                if np.min(route_cut[:,:,3])==255:
                    baseline,_=clean_for(reader,'chara/human/c0201/obj/body/b0001/texture/c0201b0001_base.tex',route_cut)
                    route_cut=separate(route_cut,match_skin_tone(route_cut,baseline))
                if id.endswith('-no-arm-line'):
                    original=reader.texture(reader.routes([reader.groups[0]])[game]);difference=np.max(np.abs(original[:,:,:3].astype(np.int16)-painted['Original'][:,:,:3].astype(np.int16)),axis=2)
                    route_cut[difference>2,3]=0
            if route_cut is not None:
                layers={label:route_cut.copy() for label in presets}
                # Named black/white presets must retain their colour, not the cutout's ink.
                if 'Black' in layers:layers['Black'][:,:,:3]=0
                if 'White' in layers:layers['White'][:,:,:3]=255
            elif pair and 'Black' in painted and 'White' in painted:
                alpha,clean=pair_layers(painted['Black'],painted['White'])
                layers={label:with_coverage(image,clean,alpha) for label,image in painted.items()}
            else:
                baseline,score=clean_for(reader,game,next(iter(painted.values())))
                layers={label:separate(image,baseline) for label,image in painted.items()}
                route_records.append(dict(Route=game,BaselineScore=round(score,3)))
            # Every preset gets its own coverage (some original variants differ).
            canonical=max(layers,key=lambda label:len(colour_model(layers[label])))
            art=layers[canonical];centers=colour_model(art);models[game]=centers;canonicals[game]=canonical
            if np.max(art[:,:,3])==0:continue
            definition['DiffuseMasks'][game]=add(binary(b'AFM1',art[:,:,3]),'.afmask')
            definition.setdefault('PresetMasks',{})[game]={label:add(binary(b'AFM1',image[:,:,3]),'.afmask') for label,image in layers.items()}
            artfiles[game]={label:add(binary(b'AFI1',image),'.afimage') for label,image in layers.items()}
            converted_routes[signature]=game
            print(' ',name,game,'prepared',flush=True)
        assert artfiles,(name,'empty artwork')
        primary_route=next((g for g in artfiles if g=='chara/bibo_mid_base.tex'),next(iter(artfiles)))
        # One stable colour model is shared by races; colour ordering is dark to light.
        primary_art=image_asset(artfiles[primary_route][canonicals[primary_route]]);centers=models[primary_route]
        definition['ColorChannels']=['Colour'] if len(centers)==1 else ['Primary','Secondary','Accent','Detail'][:len(centers)]
        definition['CustomDefaults']=[hexcolor(c) for c in centers]
        for label in presets:
            art=image_asset(artfiles[primary_route][label]);pixels=art[:,:,:3][art[:,:,3]>160]
            definition['Colors'][label]=hexcolor(np.median(pixels,axis=0)/255 if len(pixels) else centers[0])
            definition['PaletteImages'][label]={game:layers[label] for game,layers in artfiles.items()}
        for game,layers in artfiles.items():
            # Align every race's custom slots with the primary artwork's ink ordering.
            reference=image_asset(layers[canonicals[game]])
            if len(centers)>1:definition['CustomMasks'][game]=add(binary(b'AFR1',region_weights(reference,centers)),'.afregions')
        manifest['Overlays']=[d for d in manifest['Overlays'] if d['Id']!=id]+[definition]
        receipt.append(dict(Id=id,Name=name,Source=reader.path.name,Member=reader.member,Presets=list(presets),CustomColours=len(centers),Routes=len(artfiles),Extraction='transparent cutout' if cutout else 'black/white separation' if pair else 'clean baseline separation',BaselineChecks=route_records))
        checkpoint.parent.mkdir(parents=True,exist_ok=True);checkpoint.write_text(json.dumps(dict(Fingerprint=fingerprint,Definition=definition,Receipt=receipt[-1]),ensure_ascii=False),encoding='utf8')
        print(name,':',len(presets),'shader presets,',len(centers),'custom colours,',len(artfiles),'routes',flush=True)

    def open_pack(filename,member=None):
        reader=Reader(args.inputs/filename,member,scratch,args.resolution)
        if filename not in [s['File'] for s in sources]:sources.append(dict(File=filename,SHA256=sha((args.inputs/filename).read_bytes()),Author=reader.meta.get('Author'),Website=reader.meta.get('Website')))
        return reader
    def one(filename,member,id,name,cutout=None,groups=None):
        reader=open_pack(filename,member);define(reader,id,name,{'Original':reader.routes(groups)},cutout,groups)

    one('[JxT] Dainty Blossom.pmp',None,'jxt-dainty-blossom','Dainty Blossom')
    reader=open_pack('[JxT] Yucca Clanmarks.pmp');group=next(g for g in reader.groups if g['Name']=='Marking Color')
    define(reader,'jxt-yucca','Yucca Clanmarks',{o['Name']:o['Files'] for o in group['Options']},groups=[group],pair=True)
    one('[JxT] Lóng Tattoo (bibo+).pmp',None,'jxt-long','Lóng Tattoo')
    for style,folder in [('asym','Asym'),('sym','Sym')]:
        one('JxT_Hocus.zip',f'JxT_Hocus/[JxT] Hocus ({style} tat).pmp','jxt-hocus-'+style,'Hocus ('+('Asymmetric' if style=='asym' else 'Symmetric')+')',f'Hocus {folder} Cutout (Bibo+).png')
    one('JxT_Rosebud.zip','JxT_Rosebud/[JxT] Rosebud Tattoo.pmp','jxt-rosebud','Rosebud','Rosebud_Bibo.png')
    reader=open_pack('JxT_XBound(dt).zip','JxT_XBound(dt)/[JxT] X-Bound Tattoo (dt).pmp')
    for group in reader.groups[:2]:
        selected=[group,reader.groups[2]] if group['Name']=='Original' else [group]
        define(reader,'jxt-xbound'+('-no-arm-line' if group['Name']!='Original' else ''),'X-Bound'+(' (No arm line)' if group['Name']!='Original' else ''),{'Original':reader.routes(selected)},groups=selected)
    one('JxT_Tarot.zip','JxT_Tarot/[JxT] Tarot Tattoo.pmp','jxt-tarot','Tarot','Tarot_Bibo.png')
    reader=open_pack('[JxT] Wolfy Clan Marks.pmp')
    for index,group in enumerate(reader.groups[:2]):
        define(reader,'jxt-wolfy'+('-no-collarbone' if index else ''),'Wolfy Clan Marks'+(' (No collarbone)' if index else ''),{o['Name']:o['Files'] for o in group['Options'] if o.get('Files')},groups=[group],pair=True)
    one('JxT_CandyKitsune.zip','JxT_CandyKitsune/[JxT] Candy Kitsune Tattoo.pmp','jxt-candy-kitsune','Candy Kitsune','CandyKitsune_Cutout.png')
    reader=open_pack('JxT_Magnolia.zip','JxT_Magnolia/[JxT] Magnolia Tattoo (dt).pmp')
    define(reader,'jxt-magnolia','Magnolia',{g['Name']:reader.routes([g]) for g in reader.groups[:2]},'Magnolia_BLACK.png',groups=reader.groups[:2])
    reader=open_pack('[JxT] Sun Tribe Tattoo (hrothgals).pmp');group=next(g for g in reader.groups if g['Name']=='Tattoo Coloring')
    define(reader,'jxt-sun-tribe-hrothgals','Sun Tribe (Hrothgals)',{o['Name']:o['Files'] for o in group['Options']},groups=[group])
    one('JxT_StarchildTattoos.zip','JxT_StarchildTattoos/[JxT] Starchild Tattoo (BIBO).pmp','jxt-starchild','Starchild (Bibo+)','Starchild BIBO.png')
    reader=open_pack('JxT_StarchildTattoos.zip','JxT_StarchildTattoos/[JxT] Starchild Tattoo (TBSE).pmp')
    define(reader,'jxt-starchild-tbse','Starchild (TBSE)',{'Original':reader.routes()},'Starchild TBSE.png')
    one('JxT_OldWorld.zip','JxT_OldWorld/[JxT] OldWorld Tattoo.pmp','jxt-old-world','Old World','Old World - Bibo.png')
    one('JxT_Astro.zip','JxT_Astro/[JxT] Astro Tattoo.pmp','jxt-astro','Astro','Astro_Bibo.png')
    one('JxT_SunTribe.zip','JxT_SunTribe/[JxT] Sun Tribe Tattoo (dt).pmp','jxt-sun-tribe','Sun Tribe','SunTribe_BiboCutout.png')
    # Retain all previously shipped clan-mark palettes, now as shader ink fields.
    clan=next(d for d in manifest['Overlays'] if d['Id']=='clan-marks')
    clan['Author']='Juliet / Juliext (JxT)';clan['Website']='https://ko-fi.com/juliext';clan['PaletteImages']={};clan['CustomMasks']={}
    body_clean=Reader(args.inputs/'[JxT] Dainty Blossom.pmp',None,scratch,args.resolution).decode((bibo/'common/20/bibo_mid_base.tex').read_bytes())
    for label,files in clan['TextureOptions'].items():
        clan['Colors'][label]='#956556';clan['PaletteImages'][label]={}
        for material,maskpath in clan['Masks'].items():
            if material not in files:continue
            from build_assets import texture_paths
            texgame=texture_paths(assets[files[material]])[0];painted=Reader(args.inputs/'[JxT] Dainty Blossom.pmp',None,scratch,args.resolution).decode(assets[files[texgame]])
            raw=assets[maskpath];w,h=struct.unpack_from('<HH',raw,4);alpha=np.array(Image.frombytes('L',(w,h),raw[8:]).resize((args.resolution,args.resolution),Image.Resampling.BILINEAR),dtype=np.float32)/255
            if material in manifest['CleanDiffuse']:clean=Reader(args.inputs/'[JxT] Dainty Blossom.pmp',None,scratch,args.resolution).decode(assets[manifest['CleanDiffuse'][material]])[:,:,:3].astype(np.float32)/255
            else:clean=body_clean[:,:,:3].astype(np.float32)/255
            art=with_coverage(painted,clean,alpha);clan['PaletteImages'][label][material]=add(binary(b'AFI1',art),'.afimage')
            clan.setdefault('PresetMasks',{})[material]=clan.get('PresetMasks',{}).get(material,{})|{label:add(binary(b'AFM1',art[:,:,3]),'.afmask')}
            if label=='Moon Two-tone':clan['CustomMasks'][material]=add(binary(b'AFR1',region_weights(art,colour_model(art,2))),'.afregions')
    clan['TextureOptions']={};clan['ColorChannels']=['Primary','Secondary'];clan['CustomDefaults']=['#8A8491','#B589A0']
    # Default clan masks stay at their authored resolution; preset masks are separate.
    manifest['MaterialCandidates']=sorted(material_candidates|{f'chara/human/c{r:04}/obj/body/b{b:04}/material/v{v:04}/mt_c{r:04}b{b:04}_{suffix}.mtrl' for r in [101,301,1301,1701] for b in ([1,101] if r==1301 else [1]) for v in [1] for suffix in ['a','b']})
    native=args.shader.read_bytes();blob,report,_=build(native)
    manifest.update(Shader=add(blob,'.shpk'),ShaderSourceHash=sha(native),Sampler=report['Sampler'],Parameters=report['Parameters'],PaletteSamplers=report['PaletteSamplers'],PatchedVariants=report['PatchedVariants'])
    credits='Overlay artwork by Juliet / Juliext (JxT)\nhttps://ko-fi.com/juliext\n\n'+json.dumps(sources,indent=2,ensure_ascii=False)+'\n'
    assets['licenses/JxT-overlays.txt']=credits.encode('utf8')
    manifest['OverlaySources']=sources
    referenced={manifest['Shader']}|set(manifest['Tails'].values())|set(manifest['ReplacementEars'].values())|set(manifest['HighlightTips'].values())|set(manifest['CleanDiffuse'].values())|{r['Patch'] for r in manifest['Models'].values()}
    for d in manifest['Overlays']:
        referenced.update(d['Masks'].values());referenced.update(d.get('DiffuseMasks',{}).values());referenced.update(d.get('CustomMasks',{}).values())
        for table in d.get('PaletteImages',{}).values():referenced.update(table.values())
        for table in d.get('PresetMasks',{}).values():referenced.update(table.values())
        for table in d.get('TextureOptions',{}).values():referenced.update(table.values())
    for name in list(assets):
        if name not in referenced and not name.startswith('licenses/'):del assets[name]
    manifest['Hashes']={name:sha(data) for name,data in assets.items()}
    # Replace only after preparing the whole archive; originals remain untouched.
    temporary=args.catalogue.with_suffix('.expanded.zip')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as out:
        out.writestr('appearance.json',json.dumps(manifest,indent=2,ensure_ascii=False))
        for name,data in assets.items():out.writestr(name,data)
    with zipfile.ZipFile(temporary) as check:assert check.testzip() is None
    temporary.replace(args.catalogue)
    (scratch/'conversion-report.json').write_text(json.dumps(dict(Resolution=args.resolution,Shader=report,Sources=sources,Designs=receipt),indent=2,ensure_ascii=False),encoding='utf8')
    print('Converted',len(receipt),'new designs; total',len(manifest['Overlays']),'shader overlays.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--catalogue',type=Path,required=True);p.add_argument('--bibo',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);p.add_argument('--shader',type=Path,required=True);p.add_argument('--resolution',type=int,default=2048);expand(p.parse_args())
