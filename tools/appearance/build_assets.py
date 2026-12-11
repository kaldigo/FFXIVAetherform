"""Prepare Aetherform's appearance catalogue without touching installed mods.

Inputs are the accepted Aethertuft/Aetherstripe packs and original game files.
Hair/face models become source-verified reconstruction recipes, not full copies.
"""
import argparse, hashlib, json, struct, subprocess, zipfile
from pathlib import Path
from PIL import Image
from build_shader import build

def digest(b): return hashlib.sha256(b).hexdigest()

def material_shader(data):
    start=16+4*sum(data[12:15]);offset=struct.unpack_from('<H',data,10)[0]
    return data[start+offset:].split(b'\0',1)[0].decode()

def recipe(source, result):
    blocks={source[i:i+32]:i for i in range(0,max(0,len(source)-31),32)}
    commands=[];literal=bytearray();i=0
    def flush():
        if literal: commands.append(b'\1'+struct.pack('<i',len(literal))+bytes(literal));literal.clear()
    while i<len(result):
        start=blocks.get(result[i:i+32]) if i+32<=len(result) else None
        if start is None:literal.append(result[i]);i+=1;continue
        n=32
        while start+n+32<=len(source) and i+n+32<=len(result) and source[start+n:start+n+32]==result[i+n:i+n+32]:n+=32
        while start+n<len(source) and i+n<len(result) and source[start+n]==result[i+n]:n+=1
        flush();commands.append(b'\0'+struct.pack('<ii',n,start));i+=n
    flush();return b'AFP1'+struct.pack('<i',len(result))+b''.join(commands)

def texture_paths(data):
    count=data[12]+data[13]+data[14];start=16+4*count;size=struct.unpack_from('<H',data,8)[0];table=data[start:start+size]
    return [table[struct.unpack_from('<H',data,16+i*4)[0]:].split(b'\0')[0].decode() for i in range(data[12])]

def prepare(a):
    with zipfile.ZipFile(a.tuft) as tuft,zipfile.ZipFile(a.stripe) as stripe:
        tm=json.loads(tuft.read('meta.json'));sm=json.loads(stripe.read('meta.json'))
        tf=tm['DefaultData']['Files'];options={o['Name']:o for g in sm['Groups'] for o in g['Options']}
        models=[p for p in tf if p.endswith('.mdl') and ('/obj/hair/' in p or '/obj/face/' in p)]
        if a.game:
            a.raw.mkdir(parents=True,exist_ok=True);listing=a.raw/'paths.json';listing.write_text(json.dumps(models+['shader/sm5/shpk/skin.shpk']))
            subprocess.run(['dotnet','run','--project',str(Path(__file__).parents[1]/'appearance-extract/Extract.csproj'),'--',str(a.game),str(listing),str(a.raw)],check=True)
        assets={};manifest={'Schema':1,'Overlays':[],'Tails':{},'ReplacementEars':{},'HighlightTips':{},'Models':{},'CleanDiffuse':{},'CleanMaterialHashes':{},'MaterialTemplates':{}}
        def add(data,suffix):
            name='data/'+digest(data)+suffix;assets[name]=data;return name
        def take(z,path):return add(z.read(path.replace('\\','/')),Path(path.replace('\\','/')).suffix)
        native=(a.raw/'shader/sm5/shpk/skin.shpk').read_bytes();shader,report,_=build(native)
        manifest.update(Shader=add(shader,'.shpk'),ShaderSourceHash=digest(native),Sampler=report['Sampler'],Parameters=report['Parameters'],PaletteSamplers=report['PaletteSamplers'],PatchedVariants=report['PatchedVariants'])
        for game,local in tf.items():
            if game in models:
                source=(a.raw/game).read_bytes();result=tuft.read(local.replace('\\','/'));patch=recipe(source,result)
                manifest['Models'][game]={'SourceHash':digest(source),'ResultHash':digest(result),'Patch':add(patch,'.afpatch')}
            elif ('/obj/tail/' in game or 'tail_' in game) and any(f't{n:04}' in game for n in [1,3,4]):manifest['Tails'][game]=take(tuft,local)
            elif 'ears' in game:manifest['ReplacementEars'][game]=take(tuft,local)
        # Do not carry human.pbd: earring fitting needs a structural merge with the active rig.
        for group in tm['Groups']:
            if group['Name']=='Ear tips':
                option=next(o for o in group['Options'] if o['Name']=='Highlight-coloured tips')
                manifest['HighlightTips']={game:take(tuft,local) for game,local in option['Files'].items()}
        overlay={'Id':'clan-marks','Name':'Kitty Clan Mark','Method':1,
            'Colors':{'Hair':'Hair','Highlights':'Highlights','Sun Light':'#956556','Sun Dark':'#85594B'},'Masks':{},'TextureOptions':{}}
        for name,option in options.items():
            if name in overlay['Colors']:continue
            overlay['TextureOptions'][name]={game:take(stripe,local) for game,local in option['Files'].items()}
        hair=options['Hair']['Files']
        for game,local in hair.items():
            if not game.endswith('.mtrl'):continue
            face='/obj/face/' in game
            number=int(game.split('/face/f')[1][:4]) if face else None
            image=a.clan/f'prepared/f{number:04}_marks.png' if face else a.clan/'prepared/body_marks.png'
            im=Image.open(image).convert('L')
            if not im.getbbox():continue
            mask=b'AFM1'+struct.pack('<HH',*im.size)+im.tobytes();overlay['Masks'][game]=add(mask,'.afmask')
            # Native face artwork includes the original clan marks. Clean only
            # verified stock materials; retain the user's body and custom skins.
            if face:
                diffuse=texture_paths(stripe.read(local.replace('\\','/')))[0]
                manifest['CleanDiffuse'][game]=take(stripe,hair[diffuse])
                manifest['CleanMaterialHashes'][game]=digest((a.clan/'source'/game).read_bytes())
        manifest['Overlays'].append(overlay)
        credits=a.clan/'package_assets/CREDITS.txt'
        if credits.exists():assets['licenses/Aetherstripe.txt']=credits.read_bytes()
        assets['licenses/Aethertuft.txt']=(tm['Author']+'\n'+tm['Description']+'\n').encode()
        assets['licenses/shader-tools-MIT.txt']=Path(__file__).with_name('shader-tools-MIT.txt').read_bytes()
        manifest['Hashes']={name:digest(b) for name,b in assets.items()}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(a.output,'w',zipfile.ZIP_DEFLATED) as out:
            out.writestr('appearance.json',json.dumps(manifest,indent=2))
            for name,b in assets.items():out.writestr(name,b)
        with zipfile.ZipFile(a.output) as out:assert out.testzip() is None
        from validate_assets import validate
        validate(a.output,a.raw,a.tuft)
        print(json.dumps(dict(report,Models=len(models),TailFiles=len(manifest['Tails']),Assets=len(assets),Bytes=a.output.stat().st_size),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tuft',type=Path,required=True);p.add_argument('--stripe',type=Path,required=True);p.add_argument('--clan',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--game',type=Path);p.add_argument('--output',type=Path,required=True);prepare(p.parse_args())
