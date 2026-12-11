"""Release-time integrity checks that do not require an installed game."""
import hashlib,json,re,struct,sys,zipfile,zlib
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
        from shader_tools import Shpk,gpu_validate_pixel_shaders,disassemble,asm_lines,chunks,instructions,operands
        from patch_helpers import binding
        shader=Shpk(z.read(m['Shader']));assert shader.param_size==480
        # WARP creation alone cannot detect the game's material resource binding
        # classification. An unbound overlay mask can sample unrelated resources.
        for id in [m['Sampler']]+m.get('PaletteSamplers',[]):
            resource=next(v for kind,pos,v in shader.global_resources if kind=='texture' and v[0]==id)
            assert resource[3:]==(1,2,0),f'Overlay texture {id:x} is not material-bound'
        assert set(m['Parameters'])<=set(struct.unpack_from('<I',shader.data,shader.params_offset+8*i)[0] for i in range(shader.param_count))
        patched=[(s['index'],s['blob']) for s in shader.shaders if s['stage']=='ps' and any(v[0]==m['Sampler'] for kind,pos,v in s['resources'])]
        assert len(patched)==m.get('PatchedVariants',192);gpu_validate_pixel_shaders(patched)
        # Ordinary skin materials share the extended shader. They must default
        # to zero effect when they have no AF parameters or overlay textures.
        for i in range(4):
            assert struct.unpack_from('<4f',shader.data,shader.defaults_offset+416+i*16)==(0,0,0,-1)
        # Inspect the actual injected input moves for all variants. The helper
        # receives native colour, pre-decal base and scalar decal opacity, then
        # changes only (overlay-base)*(1-opacity). GPU tests verify that formula.
        for index,blob in patched:
            text=disassemble(blob);mat=binding(text,'g_MaterialParameter','cb');decal=binding(text,'g_DecalColor','cb')
            lines=asm_lines(text);parts=dict(chunks(blob));_,code=instructions(parts.get(b'SHEX',parts.get(b'SHDR')))
            decal_point=next(i for i,line in enumerate(lines) if line.startswith('mad r') and re.search(r'cb'+str(decal)+r'\[0\]\.[xyzw]{4}$',line))
            overlay_point=next(i for i in range(decal_point+1,len(lines)) if re.search(r'cb'+str(mat)+r'\[(26|27|28|29)\]',lines[i]))
            combine=max(i for i in range(decal_point+1,overlay_point) if lines[i].startswith('mad r'))
            assert all(lines[i].startswith('mov r') for i in [combine-2,combine-1,combine+1]),f'Missing decal input capture in variant {index}'
            native=code[combine];args=operands(native);dest=native[slice(*args[0])];components=[j for j in range(4) if dest[0]&(1<<(4+j))]
            base=native[slice(*args[3])];swizzle=[(base[0]>>(4+2*j))&3 for j in components]
            copied=code[combine-2];source=copied[slice(*operands(copied)[1])]
            assert source[1:]==base[1:] and [(source[0]>>(4+2*j))&3 for j in range(3)]==swizzle,f'Wrong pre-decal base in variant {index}'
            copied=code[combine-1];args_copy=operands(copied);destination=copied[slice(*args_copy[0])];source=copied[slice(*args_copy[1])]
            base_dest=code[combine-2][slice(*operands(code[combine-2])[0])]
            assert destination[1:]==base_dest[1:] and (destination[0]>>4)&15==8,f'Decal opacity is not packed with its base in variant {index}'
            candidates=[native[slice(*operand)] for operand in args[1:3]]
            assert any(source[1:]==candidate[1:] and len({(candidate[0]>>(4+2*j))&3 for j in components})==1 and ((source[0]>>4)&3)==((candidate[0]>>(4+2*components[0]))&3) for candidate in candidates),f'Wrong decal opacity in variant {index}'
        print(f'Appearance catalogue verified: {len(m["Hashes"])} hashes, {len(m["Models"])} source-verified recipes, {len(patched)} WARP-validated shader variants.')

if __name__=='__main__':check(Path(sys.argv[1]))
