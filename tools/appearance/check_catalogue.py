"""Release-time integrity checks that do not require an installed game."""
import hashlib,json,struct,sys,zipfile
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
        for overlay in m['Overlays']:
            for material,mask in overlay['Masks'].items():
                raw=z.read(mask);assert raw[:4]==b'AFM1';w,h=struct.unpack_from('<HH',raw,4);assert len(raw)==8+w*h
            for option in overlay['TextureOptions'].values():assert set(option.values())<=set(m['Hashes'])
        # Creation on WARP checks DXBC resource declarations and executable code.
        from shader_tools import Shpk,gpu_validate_pixel_shaders
        shader=Shpk(z.read(m['Shader']));assert shader.param_size==480
        assert set(m['Parameters'])<=set(struct.unpack_from('<I',shader.data,shader.params_offset+8*i)[0] for i in range(shader.param_count))
        patched=[(s['index'],s['blob']) for s in shader.shaders if s['stage']=='ps' and any(v[0]==m['Sampler'] for kind,pos,v in s['resources'])]
        assert len(patched)==192;gpu_validate_pixel_shaders(patched)
        print(f'Appearance catalogue verified: {len(m["Hashes"])} hashes, {len(m["Models"])} source-verified recipes, {len(patched)} WARP-validated shader variants.')

if __name__=='__main__':check(Path(sys.argv[1]))
