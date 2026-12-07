"""Choose shared custom-colour slots across every supported race and preset."""
import argparse,json,struct,zipfile
from pathlib import Path
import numpy as np
from expand_catalogue import BlobStore,sha,colour_model,region_weights,hexcolor

def normalize(catalogue,scratch,bibo=None):
    blobs=BlobStore(scratch/'blobs')
    with zipfile.ZipFile(catalogue) as z:
        m=json.loads(z.read('appearance.json'))
        for name in z.namelist():
            if name!='appearance.json':blobs[name]=z.read(name)
    def image(name):
        b=blobs[name];w,h=struct.unpack_from('<HH',b,4);return np.frombuffer(b,np.uint8,offset=8).reshape(h,w,4)
    if bibo and (bibo/'meta.json').exists():
        from build_assets import texture_paths
        bm=json.loads((bibo/'meta.json').read_text(encoding='utf-8-sig'));layouts={}
        for group in bm.get('Groups',[]):
            for option in group.get('Options',[]):
                for game,local in option.get('Files',{}).items():
                    if game in m['MaterialCandidates']:
                        paths=texture_paths((bibo/local.replace('\\','/')).read_bytes())
                        if paths:layouts[game]=paths[0]
        for material in m['MaterialCandidates']:
            import re
            match=re.search(r'/c(0101|0301|1301|1701)/obj/body/b(\d+)/material/.*_(a|b)\.mtrl$',material)
            if match:layouts[material]=f'chara/human/c{match[1]}/obj/body/b{match[2]}/texture/c{match[1]}b{match[2]}'+('_b_d.tex' if match[3]=='b' else '_base.tex')
        m['MaterialLayouts']=layouts
    for definition in m['Overlays']:
        if not definition.get('PaletteImages'):continue
        candidates={};models={}
        for label,routes in definition['PaletteImages'].items():
            if definition['Id']=='clan-marks' and label!='Moon Two-tone':continue
            for route,path in routes.items():
                model=colour_model(image(path),2 if definition['Id']=='clan-marks' else 4)
                if len(model)>len(models.get(route,[])):candidates[route]=path;models[route]=model
        if not candidates:continue
        representative=max(candidates,key=lambda route:len(models[route]));centers=models[representative]
        # Different art layouts can have a different number of inks. Shared slots
        # are based on the richest layout; single-colour layouts use one slot only.
        definition['ColorChannels']=['Colour'] if len(centers)==1 else ['Primary','Secondary','Accent','Detail'][:len(centers)]
        definition['CustomDefaults']=[hexcolor(c) for c in centers];definition['CustomMasks']={}
        for route,path in candidates.items():
            art=image(path)
            if len(centers)>1:
                if len(models[route])==1:
                    slot=int(np.argmin(np.sum((centers-models[route][0])**2,axis=1)))
                    regions=np.zeros(art.shape,np.uint8);regions[:,:,slot]=np.where(art[:,:,3]>0,255,0)
                else:regions=region_weights(art,centers)
                b=b'AFR1'+struct.pack('<HH',art.shape[1],art.shape[0])+regions.tobytes();name='data/'+sha(b)+'.afregions';blobs[name]=b;definition['CustomMasks'][route]=name
            canonical_label=next((label for label,paths in definition['PaletteImages'].items() if paths.get(route)==path),'')
            canonical_mask=definition.get('PresetMasks',{}).get(route,{}).get(canonical_label)
            if canonical_mask:definition.setdefault('PresetMasks',{}).setdefault(route,{})['Custom']=canonical_mask
            if route in definition.get('DiffuseMasks',{}):definition['DiffuseMasks'][route]=definition.get('PresetMasks',{}).get(route,{}).get(next((label for label,paths in definition['PaletteImages'].items() if paths.get(route)==path),''),definition['DiffuseMasks'][route])
        print(definition['Name'],':',len(centers),'independent custom colours across all layouts',flush=True)
    referenced={m['Shader']}|set(m['Tails'].values())|set(m['ReplacementEars'].values())|set(m['HighlightTips'].values())|set(m['CleanDiffuse'].values())|{r['Patch'] for r in m['Models'].values()}
    for definition in m['Overlays']:
        for name in ['Masks','DiffuseMasks','CustomMasks']:referenced.update(definition.get(name,{}).values())
        for name in ['PaletteImages','PresetMasks','TextureOptions']:
            for table in definition.get(name,{}).values():referenced.update(table.values())
    for name in list(blobs):
        if name not in referenced and not name.startswith('licenses/'):del blobs[name]
    m['Hashes']={name:sha(data) for name,data in blobs.items()};temporary=catalogue.with_suffix('.normalized.zip')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('appearance.json',json.dumps(m,indent=2,ensure_ascii=False))
        for name,data in blobs.items():z.writestr(name,data)
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    temporary.replace(catalogue)
    print('Normalized catalogue bytes:',catalogue.stat().st_size,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('catalogue',type=Path);p.add_argument('scratch',type=Path);p.add_argument('--bibo',type=Path,default=Path('D:/Games/Mods/Penumbra/Bibo+'));a=p.parse_args();normalize(a.catalogue,a.scratch,a.bibo)
