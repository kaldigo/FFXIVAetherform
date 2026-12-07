"""Release-time integrity checks that do not require an installed game."""
import hashlib,json,struct,sys,zipfile,zlib
from pathlib import Path

def check(path):
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('appearance.json'))
        assert m['Schema']==1 and len(m['Parameters'])==4 and z.testzip() is None
        assert set(z.namelist())==set(m['Hashes'])|{'appearance.json'}
        for name,expected in m['Hashes'].items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert hashlib.sha256(z.read(name)).hexdigest()==expected,name
        assert not any('human.pbd' in p for p in m['Tails']|m['ReplacementEars'])
        assert all('/obj/tail/' in p or 'tail_' in p for p in m['Tails'])
        assert all(p.endswith('.afpatch') for p in (r['Patch'] for r in m['Models'].values()))
        def decode(raw):return raw[:3]+b'1'+raw[4:8]+zlib.decompress(raw[8:]) if raw[:4] in [b'AFI2',b'AFR2',b'AFM2'] else raw
        for overlay in m['Overlays']:
            for material,mask in (overlay['Masks']|overlay.get('DiffuseMasks',{})).items():
                raw=decode(z.read(mask));assert raw[:4]==b'AFM1';w,h=struct.unpack_from('<HH',raw,4);assert len(raw)==8+w*h
            for table in overlay.get('PresetMasks',{}).values():
                for mask in table.values():
                    raw=decode(z.read(mask));assert raw[:4]==b'AFM1';w,h=struct.unpack_from('<HH',raw,4);assert len(raw)==8+w*h
            for table in overlay.get('PaletteImages',{}).values():
                for image in table.values():
                    raw=decode(z.read(image));assert raw[:4]==b'AFI1';w,h=struct.unpack_from('<HH',raw,4);assert len(raw)==8+w*h*4
            for image in overlay.get('CustomMasks',{}).values():
                raw=decode(z.read(image));assert raw[:4]==b'AFR1';w,h=struct.unpack_from('<HH',raw,4);assert len(raw)==8+w*h*4
            assert 1<=len(overlay.get('ColorChannels',['Colour']))<=4
            for option in overlay['TextureOptions'].values():assert set(option.values())<=set(m['Hashes'])
        # Creation on WARP checks DXBC resource declarations and executable code.
        from shader_tools import Shpk,gpu_validate_pixel_shaders
        shader=Shpk(z.read(m['Shader']));assert shader.param_size==480
        # WARP creation alone cannot detect the game's material resource binding
        # classification. An unbound overlay mask can sample unrelated resources.
        for id in [m['Sampler']]+m.get('PaletteSamplers',[]):
            resource=next(v for kind,pos,v in shader.global_resources if kind=='texture' and v[0]==id)
            assert resource[3:]==(1,2,0),f'Overlay texture {id:x} is not material-bound'
        assert set(m['Parameters'])<=set(struct.unpack_from('<I',shader.data,shader.params_offset+8*i)[0] for i in range(shader.param_count))
        patched=[(s['index'],s['blob']) for s in shader.shaders if s['stage']=='ps' and any(v[0]==m['Sampler'] for kind,pos,v in s['resources'])]
        assert len(patched)==m.get('PatchedVariants',192);gpu_validate_pixel_shaders(patched)
        print(f'Appearance catalogue verified: {len(m["Hashes"])} hashes, {len(m["Models"])} source-verified recipes, {len(patched)} WARP-validated shader variants.')

if __name__=='__main__':check(Path(sys.argv[1]))
