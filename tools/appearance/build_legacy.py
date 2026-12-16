"""Build a verified delta against the catalogue shader for tattoo-enabled torso materials."""
import gzip, hashlib, json, struct, zipfile
from pathlib import Path
from shader_tools import Shpk, chunks, container, instructions, asm_lines, disassemble, gpu_validate_pixel_shaders
from patch_helpers import binding

assets = Path(__file__).resolve().parents[2] / 'assets'
with zipfile.ZipFile(assets / 'appearance.zip') as z:
    manifest = json.loads(z.read('appearance.json'))
    source = z.read(manifest['Shader'])
shader = Shpk(source)
output = bytearray(source)
native = 0x0237cb94
private = 0x84a8d989  # g_AFLegacyMark
validated = []

def bind(resources, shared=False):
    for kind, pos, values in resources:
        if kind == 'texture' and values[0] == native:
            struct.pack_into('<I', output, pos, private)
            if shared:
                assert values[3:] == (1, 1, 0)
                struct.pack_into('<H', output, pos + 12, 2)  # material-owned

bind(shader.global_resources, True)
for row in shader.shaders:
    bind(row['resources'])
    if row['stage'] != 'ps' or not any(v[0] == manifest['Sampler'] for _, _, v in row['resources']):
        continue
    blob = row['blob']
    text = disassemble(blob)
    cb = binding(text, 'g_DecalColor', 'cb')
    lines = asm_lines(text)
    parts = chunks(blob)
    name, data = next((n,b) for n,b in parts if n in (b'SHEX',b'SHDR'))
    version, code = instructions(data)
    # The selected material controls visibility. Preserve decal UV, RGB, texture
    # coverage and compositing, independent of the game-bound enable multiplier.
    indices = [i for i,l in enumerate(lines) if l.startswith('mul ') and l.endswith(f'cb{cb}[0].w')]
    assert len(indices) == 1, (row['index'], [l for l in lines if f'cb{cb}[0]' in l])
    ins = code[indices[0]]
    assert ins[-3:] == [0x20803a, cb, 0]
    ins[0] -= 1 << 24
    ins[-3:] = [0x4001, 0x3f800000, 0x0100003a]  # immediate 1.0, then nop
    words = [version, len(data)//4] + [w for ins in code for w in ins]
    rebuilt = container([(n, struct.pack(f'<{len(words)}I', *words) if n == name else b) for n,b in parts])
    assert len(rebuilt) == len(blob)
    pos = shader.blobs_offset + row['offset'] + row['extra']
    output[pos:pos+len(blob)] = rebuilt
    validated.append((row['index'], rebuilt))
assert len(validated) == manifest['PatchedVariants']
gpu_validate_pixel_shaders(validated)
result = Shpk(bytes(output))
assert any(k == 'texture' and v[0] == private and v[3:] == (1,2,0) for k,p,v in result.global_resources)
assert not any(k == 'texture' and v[0] == native for row in result.shaders for k,p,v in row['resources'])
delta = bytes(a ^ b for a,b in zip(source,output,strict=True))
payload = hashlib.sha256(source).digest() + hashlib.sha256(output).digest() + gzip.compress(delta,mtime=0)
(assets / 'legacy-skin.delta').write_bytes(payload)
print(len(validated), 'Legacy variants validated, delta bytes', len(payload))
