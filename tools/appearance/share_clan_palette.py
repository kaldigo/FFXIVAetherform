"""Apply the shared Kitty/Wolfy palette and rebuild the material-bound shader."""
import argparse,json,struct,zipfile
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image
from expand_catalogue import BlobStore,sha
from build_shader import build

COLORS={'Hair':'Hair','Highlights':'Highlights','Sun Light':'#956556','Sun Dark':'#85594B','Moon Two-tone':'#7D6A6C','Moon Muted':'#99817D','Moon Light':'#C9B3AA'}
DEFAULTS=['#7D6A6C','#A1807E']

def share(catalogue,scratch,shader):
    blobs=BlobStore(scratch/'blobs')
    with zipfile.ZipFile(catalogue) as z:
        m=json.loads(z.read('appearance.json'))
        for name in z.namelist():
            if name!='appearance.json':blobs[name]=z.read(name)
    clan=next(d for d in m['Overlays'] if d['Id']=='clan-marks')
    clan['Colors']=COLORS.copy();clan['ColorChannels']=['Primary','Secondary'];clan['CustomDefaults']=DEFAULTS.copy()
    def add(data,suffix):
        name='data/'+sha(data)+suffix;blobs[name]=data;return name
    # Carry Kitty's existing whole-mark two-tone arrangement onto the larger
    # Wolfy marks. Propagate labels from marked pixels, then vote per connected
    # Wolfy mark so the recolouring never introduces a seam within a stripe.
    body=next(path for route,path in clan['CustomMasks'].items() if '/body/' in route)
    raw=blobs[body];w,h=struct.unpack_from('<HH',raw,4)
    regions=np.frombuffer(raw,np.uint8,offset=8).reshape(h,w,4)
    small=np.array(Image.fromarray(regions).resize((256,256),Image.Resampling.NEAREST))
    seed=small[:,:,:2].max(axis=2)>0;labels=np.full((256,256),-1,np.int8)
    labels[seed]=small[:,:,:2].argmax(axis=2)[seed];queue=deque(map(tuple,np.argwhere(seed)))
    while queue:
        y,x=queue.popleft()
        for yy,xx in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
            if 0<=yy<256 and 0<=xx<256 and labels[yy,xx]<0:labels[yy,xx]=labels[y,x];queue.append((yy,xx))
    if not np.any(labels==1):raise ValueError('Kitty two-tone assignment has no secondary ink')
    for d in m['Overlays']:
        if d['Id'] not in ['jxt-wolfy','jxt-wolfy-no-collarbone']:continue
        d['SourceColors']=d['Colors'];d['Colors']=COLORS.copy();d['SharedPalette']='clan-marks'
        d['ColorChannels']=clan['ColorChannels'].copy();d['CustomDefaults']=DEFAULTS.copy()
        d['PaletteImages']={'Moon Two-tone':{}};d['CustomMasks']={};d['PresetMasks']={}
        for route,mask in d['DiffuseMasks'].items():
            raw=blobs[mask];w,h=struct.unpack_from('<HH',raw,4);alpha=np.frombuffer(raw,np.uint8,offset=8).reshape(h,w)
            marked=np.array(Image.fromarray(alpha).resize((256,256),Image.Resampling.BOX))>8
            votes=labels.copy();seen=np.zeros_like(marked)
            for y,x in np.argwhere(marked):
                if seen[y,x]:continue
                component=[];todo=[(y,x)];seen[y,x]=True
                while todo:
                    yy,xx=todo.pop();component.append((yy,xx))
                    for ny,nx in [(yy-1,xx),(yy+1,xx),(yy,xx-1),(yy,xx+1)]:
                        if 0<=ny<256 and 0<=nx<256 and marked[ny,nx] and not seen[ny,nx]:seen[ny,nx]=True;todo.append((ny,nx))
                ys,xs=np.array(component).T;votes[ys,xs]=int(np.mean(labels[ys,xs])>=.5)
            full=np.array(Image.fromarray(votes.astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST))
            weights=np.zeros((h,w,4),np.uint8)
            weights[:,:,0]=np.where((alpha>0)&(full==0),255,0);weights[:,:,1]=np.where((alpha>0)&(full==1),255,0)
            art=np.zeros((h,w,4),np.uint8);art[:,:,:3]=np.where(full[:,:,None]==0,[125,106,108],[161,128,126]);art[:,:,3]=alpha
            d['CustomMasks'][route]=add(b'AFR1'+struct.pack('<HH',w,h)+weights.tobytes(),'.afregions')
            d['PaletteImages']['Moon Two-tone'][route]=add(b'AFI1'+struct.pack('<HH',w,h)+art.tobytes(),'.afimage')
        print(d['Name']+': shared Kitty palette, two independent custom inks',flush=True)
    data,report,_=build(shader.read_bytes());m['Shader']=add(data,'.shpk');m.update({k:v for k,v in report.items() if k in ['Parameters','Sampler','PaletteSamplers','PatchedVariants']})
    keep={m['Shader']}|set(m['Tails'].values())|set(m['ReplacementEars'].values())|set(m['HighlightTips'].values())|set(m['CleanDiffuse'].values())|{r['Patch'] for r in m['Models'].values()}
    for d in m['Overlays']:
        for field in ['Masks','DiffuseMasks','CustomMasks']:keep.update(d.get(field,{}).values())
        for field in ['PaletteImages','PresetMasks','TextureOptions']:
            for table in d.get(field,{}).values():keep.update(table.values())
    for name in list(blobs):
        if name not in keep and not name.startswith('licenses/'):del blobs[name]
    m['Hashes']={name:sha(data) for name,data in blobs.items()};temp=catalogue.with_suffix('.shared.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('appearance.json',json.dumps(m,indent=2,ensure_ascii=False))
        for name,data in blobs.items():z.writestr(name,data)
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(catalogue)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('catalogue',type=Path);p.add_argument('scratch',type=Path);p.add_argument('shader',type=Path);a=p.parse_args();share(a.catalogue,a.scratch,a.shader)
