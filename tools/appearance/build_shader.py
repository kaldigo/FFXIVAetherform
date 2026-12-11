"""Extend native skin shading with four independent opt-in mask/colour layers.

Adapted from Aetherstripe's lipstick-preserving shader extension. Original
instructions remain intact. Fixed inks paint the sampled diffuse before native
skin shading; dynamic ink composes beneath native decals before material tint.
"""
import json, re, struct, zlib
from functools import lru_cache
from pathlib import Path
from shader_tools import Shpk, compile_hlsl, disassemble, chunks, container, instructions, asm_lines, operands, register_operand, move, gpu_validate_pixel_shaders
from patch_helpers import binding, relocate

def crc(name): return zlib.crc32(name.encode()) ^ 0xffffffff
PARAMETERS = [crc(f'g_AetherformOverlayColor{i}') for i in range(4)]
SAMPLER = crc('g_SamplerAetherformOverlay')
PALETTES = [crc(f'g_SamplerAetherformPalette{i}') for i in range(4)]

@lru_cache(maxsize=128)
def helper(mat, custom, frame, diffuse, sampler, texture, paint=False):
    palette_declarations='\n'.join(f'Texture2D<float4> palette{i}:register(t{texture+1+i});' for i in range(4))
    active='any(((modes>=0) && (modes<.5)) || ((modes>=2.5) && (modes<3.5)))' if paint else 'any(((modes>=.5) && (modes<2.5)) || ((modes>=3.5) && (modes<4.5)))'
    signature='float2 uv:TEXCOORD0, float3 nativeColor:COLOR0'+('' if paint else ', float4 decalData:COLOR1')
    unpack='' if paint else 'float3 decalBase=decalData.rgb; float decalAlpha=decalData.a;'
    initial='nativeColor' if paint else 'decalBase'
    output='result' if paint else 'nativeColor+(result-decalBase)*(1-decalAlpha)'
    source = f'''cbuffer Material:register(b{mat}) {{ float4 material[30]; }};
cbuffer Customize:register(b{custom}) {{ float4 customize[7]; }};
cbuffer Frame:register(b{frame}) {{ float4 frame[1]; }};
Texture2D<float4> diffuseMap:register(t{diffuse});
Texture2D<float4> overlayMap:register(t{texture});
{palette_declarations}
SamplerState normalSampler:register(s{sampler});
float3 main({signature}):SV_Target0 {{
 {unpack}
 float3 result={initial};
 // Ordinary skin materials use disabled defaults. Avoid sampling optional
 // overlay textures unless this material actually enables a layer.
 float4 modes=float4(material[26].w,material[27].w,material[28].w,material[29].w);
 [branch] if({active}) {{
 float bias=material[16].x+frame[0].w;
 uint maskWidth,maskHeight;
 overlayMap.GetDimensions(maskWidth,maskHeight);
 [branch] if(maskWidth>0 && maskHeight>0 && isfinite(bias)) {{
 float4 masks=overlayMap.SampleBias(normalSampler,uv,bias);
 [branch] if(all(isfinite(masks))) {{
 masks=saturate(masks);
'''
    if not paint:
        source += f''' uint diffuseWidth,diffuseHeight;
 diffuseMap.GetDimensions(diffuseWidth,diffuseHeight);
 [branch] if(diffuseWidth>0 && diffuseHeight>0) {{
 float3 base=diffuseMap.SampleBias(normalSampler,uv,bias).rgb;
 [branch] if(all(isfinite(base)) && all(base>=0) && all(base<=1)) {{
 float3 shading=base*base;
'''
    for i, channel in enumerate('rgba'):
        source += f'''float4 layer{i}=material[{26+i}];
 [branch] if(masks.{channel}>0 && isfinite(layer{i}.w)) {{
'''
        # Validate premultiplied artwork before division. An unavailable or
        # corrupt optional texture leaves the preceding skin/layer untouched.
        palette = f''' uint paletteWidth{i},paletteHeight{i};
 palette{i}.GetDimensions(paletteWidth{i},paletteHeight{i});
 [branch] if(paletteWidth{i}>0 && paletteHeight{i}>0) {{
 float4 sampled{i}=palette{i}.SampleBias(normalSampler,uv,bias);
 [branch] if(all(isfinite(sampled{i})) && sampled{i}.a>0 && sampled{i}.a<=1 && all(sampled{i}.rgb>=0) && all(sampled{i}.rgb<=sampled{i}.aaa*1.00001)) {{
'''
        if paint:
            # ResolveColor supplies linear sRGB; extracted palette textures already
            # contain encoded diffuse ink. Blend both before native skin shading,
            # exactly where the source mods painted their diffuse textures.
            source += f''' [branch] if(layer{i}.w>=0 && layer{i}.w<.5 && all(isfinite(layer{i}.rgb)) && all(layer{i}.rgb>=0) && all(layer{i}.rgb<=1)) {{
 float3 ink{i}=lerp(layer{i}.rgb*12.92,1.055*pow(max(layer{i}.rgb,0),1.0/2.4)-.055,step(.0031308,layer{i}.rgb));
 result=lerp(result,ink{i},masks.{channel});
 }}
 [branch] if(layer{i}.w>=2.5 && layer{i}.w<3.5) {{
'''+palette+f''' float3 art{i}=saturate(sampled{i}.rgb/max(sampled{i}.a,1e-8));
 result=lerp(result,art{i},masks.{channel});
 }} }} }}
'''
        else:
            # Compose against the pre-decal base, then add only the uncovered
            # colour delta to the native result. This preserves native decals
            # and exactly retains the old dynamic colour when decal alpha is 0,
            # including native tile/detail coefficients on the base skin.
            source += f''' [branch] if((layer{i}.w>=.5 && layer{i}.w<2.5)||(layer{i}.w>=3.5 && layer{i}.w<4.5)) {{
 float3 ink{i}=layer{i}.w>=1.5?customize[3].rgb:customize[2].rgb;
 // Use Aetherstripe's linked-colour shading calculation. Mode 4 remains
 // an alias for Highlights for compatibility with existing generated material.
 [branch] if(all(isfinite(ink{i})) && all(ink{i}>=0)) result=lerp(result,ink{i}*shading,masks.{channel});
 }}
 [branch] if(layer{i}.w>=0 && layer{i}.w<.5 && all(isfinite(layer{i}.rgb)) && all(layer{i}.rgb>=0) && all(layer{i}.rgb<=1)) result=lerp(result,decalBase,masks.{channel});
 [branch] if(layer{i}.w>=2.5 && layer{i}.w<3.5) {{
'''+palette+''' result=lerp(result,decalBase,masks.'''+channel+''');
 } } }
'''
        source+=' }\n'
    source += ('}}' if not paint else '')+f'}}}}}} return {output}; }}'
    blob=compile_hlsl(source); t=disassemble(blob); parts=dict(chunks(blob)); _, code=instructions(parts.get(b'SHEX',parts.get(b'SHDR'))); lines=asm_lines(t)
    body=[ins for line,ins in zip(lines,code) if not line.startswith('dcl_') and line!='ret']
    assert not any(line.startswith(('loop','call','discard','retc')) for line in lines)
    # Scalar semantics can be packed into v0.z by the compiler. Keep decal
    # base+opacity in one float4 and assert the executable input contract.
    inputs=[line for line in lines if line.startswith('dcl_input_ps ')]
    expected=['dcl_input_ps linear v0.xy','dcl_input_ps linear v1.xyz']+([] if paint else ['dcl_input_ps linear v2.xyzw'])
    assert inputs==expected,inputs
    declaration=[ins for line,ins in zip(lines,code) if line.startswith('dcl_resource_texture2d') and any(re.search(r'\bt'+str(slot)+r'\b',line) for slot in range(texture,texture+5))]
    assert len(declaration)==5
    return body,int(re.search(r'^dcl_temps (\d+)',t,re.M)[1]),declaration,source

def reflection(body):
    b=bytearray(body); count,offset=struct.unpack_from('<II',b)
    for i in range(count):
        p=offset+24*i; name,nvars,varoff,size,flags,kind=struct.unpack_from('<6I',b,p)
        if bytes(b[name:]).split(b'\0')[0]!=b'g_MaterialParameter':continue
        assert size==416
        struct.pack_into('<I',b,p+12,480);struct.pack_into('<I',b,varoff+8,480)
        typ=struct.unpack_from('<I',b,varoff+16)[0];assert struct.unpack_from('<H',b,typ+8)[0]==26;struct.pack_into('<H',b,typ+8,30)
    return bytes(b)

def patch(blob):
    t=disassemble(blob)
    if not re.search(r'^// g_CustomizeParameter\s+cbuffer',t,re.M):return None
    mat=binding(t,'g_MaterialParameter','cb');custom=binding(t,'g_CustomizeParameter','cb');frame=binding(t,'g_PbrParameterCommon','cb')
    diffuse=binding(t,'g_SamplerDiffuse.T','t');sampler=binding(t,'g_SamplerNormal.S','s')
    texture=max(map(int,re.findall(r'\bt(\d+)\b',t)))+1
    body,temps,decl,source=helper(mat,custom,frame,diffuse,sampler,texture)
    paint_body,paint_temps,paint_decl,paint_source=helper(mat,custom,frame,diffuse,sampler,texture,True)
    parts=chunks(blob); shex=next(b for n,b in parts if n in (b'SHEX',b'SHDR')); version,code=instructions(shex); lines=asm_lines(t)
    # Preserve every native decal instruction. Insert after the native decal
    # composite, before material tint, passing its pre-decal base and opacity.
    # The helper adds (overlay-base)*(1-opacity) to the already shaded result.
    decal=binding(t,'g_DecalColor','cb')
    decal_points=[i for i,line in enumerate(lines) if line.startswith('mad r') and re.search(r'cb'+str(decal)+r'\[0\]\.[xyzw]{4}$',line)]
    assert len(decal_points)==1
    tint=[i for i,line in enumerate(lines) if re.fullmatch(r'mul r\d+\.[xyzw]{3}, cb'+str(mat)+r'\[0\]\.[xyzw]{4}, cb'+str(mat)+r'\[0\]\.[xyzw]{4}',line)]
    assert len(tint)==1
    point=tint[0]-1
    assert point>decal_points[0] and lines[point].startswith('mad r')
    # Current native skin variants use v2.xy for the primary diffuse UV.
    assert re.search(r'sample[^\n]*v2\.[xyzw]+, t'+str(diffuse)+r'\.',t)
    samples=[i for i,line in enumerate(lines) if line.startswith('sample') and re.search(r'\bt'+str(diffuse)+r'\.',line)]
    assert len(samples)==1
    paint_point=samples[0]
    assert re.search(r'\) r\d+\.xyz[w]?,',lines[paint_point])
    assert paint_point<point
    old_temps=int(re.search(r'^dcl_temps (\d+)',t,re.M)[1]);base=old_temps;result=base+1
    def splice(target,helper_body,paint=False):
        start,end=operands(target)[0];dest=target[start:end].copy()
        if paint:dest[0]=(dest[0]&~(15<<4))|(7<<4)
        assert ((dest[0]>>12)&255)==0
        components=[i for i in range(4) if (dest[0]>>(4+i))&1];assert len(components)==3
        first=move(register_operand(base,7),register_operand(dest[1],swizzle=tuple(components+[components[0]])))
        swizzle=[0]*4
        for channel,position in enumerate(components):swizzle[position]=channel
        last=move(dest,register_operand(result,swizzle=tuple(swizzle)))
        if paint:return [],[first]+relocate(helper_body,base,result,old_temps+3)+[last]
        # Native mad: colour = opacity * (decalColour - base) + base.
        args=operands(target);assert len(args)==4
        scalar=[]
        for operand in args[1:3]:
            candidate=target[slice(*operand)].copy()
            if ((candidate[0]>>12)&255)!=0:continue
            channels=[(candidate[0]>>(4+2*j))&3 for j in components]
            if len(set(channels))==1:scalar.append((candidate,channels[0]))
        assert len(scalar)==1
        opacity,channel=scalar[0]
        opacity[0]=(opacity[0]&~(255<<4))|(sum(channel<<(2*j) for j in range(4))<<4)
        under=target[slice(*args[3])].copy();assert ((under[0]>>12)&255)==0
        swizzle=[(under[0]>>(4+2*j))&3 for j in range(4)]
        ordered=[swizzle[j] for j in components+[components[0]]]
        under[0]=(under[0]&~(255<<4))|(sum(v<<(2*j) for j,v in enumerate(ordered))<<4)
        # Capture before the native MAD: the compiler can reuse either source
        # register for its output. Copying afterwards loses the original value.
        before=[move(register_operand(old_temps+2,7),under),move(register_operand(old_temps+2,8),opacity)]
        after=[first]+relocate(helper_body,base,result,old_temps+3,{2:old_temps+2})+[last]
        return before,after
    injections={point:splice(code[point],body),paint_point:splice(code[paint_point],paint_body,True)}
    before=[x.copy() for x in code]
    for i,line in enumerate(lines):
        if line.startswith('dcl_temps '):code[i][1]=old_temps+3+max(temps,paint_temps)
        if line.startswith(f'dcl_constantbuffer CB{mat}['):code[i][operands(code[i])[0][0]+2]=30
    for line,a,b in zip(lines,before,code):
        if not line.startswith(('dcl_temps ',f'dcl_constantbuffer CB{mat}[')):assert a==b
    for index,(before,after) in sorted(injections.items(),reverse=True):
        code[index+1:index+1]=after
        code[index:index]=before
    at=next(i for i,line in enumerate(lines) if line.startswith('dcl_resource_'))
    code[at:at]=paint_decl
    words=[version,0]+[word for ins in code for word in ins];words[1]=len(words)
    replacement=struct.pack('<'+'I'*len(words),*words)
    rebuilt=container([(n,replacement if n in (b'SHEX',b'SHDR') else reflection(b) if n==b'RDEF' else b) for n,b in parts if n!=b'STAT'])
    return rebuilt,texture,paint_source+"\n// Hair/Highlights finish\n"+source

def build(original):
    native=Shpk(original);assert native.param_size==416 and native.has_defaults
    names=[b'g_SamplerAetherformOverlay\0']+[f'g_SamplerAetherformPalette{i}\0'.encode() for i in range(4)]
    name_offsets=[len(original)-native.strings_offset+sum(map(len,names[:i])) for i in range(5)]
    resource_ids=[SAMPLER]+PALETTES
    metadata=bytearray(original[:88]);payload=bytearray();patched=[];sources={}
    for s in native.shaders:
        result=patch(s['blob']) if s['stage']=='ps' else None
        blob=s['blob'] if result is None else result[0]
        if result is not None:patched.append((s['index'],blob));sources[str(s['index'])]=result[2]
        resources=[]
        for kind,pos,values in s['resources']:
            values=list(values)
            if kind=='cb' and values[0]==0x64d12851:values[-1]=30
            resources.append((kind,values))
        if result is not None:
            for i in range(5):resources.append(('texture',[resource_ids[i],name_offsets[i],len(names[i])-1,1,result[1]+i,0]))
        # Resource entries are grouped in the order declared by ShPk.
        resources.sort(key=lambda r:['cb','sampler','uav','texture'].index(r[0]))
        while len(payload)%4:payload.append(0)
        offset=len(payload);extra=original[native.blobs_offset+s['offset']:native.blobs_offset+s['offset']+s['extra']];out=extra+blob;payload.extend(out)
        descriptor=bytearray(original[s['descriptor']:s['descriptor']+20]);struct.pack_into('<II',descriptor,0,offset,len(out))
        struct.pack_into('<4H',descriptor,8,*[sum(kind==k for kind,_ in resources) for k in ('cb','sampler','uav','texture')]);metadata.extend(descriptor)
        for _,values in resources:metadata.extend(struct.pack('<II4H',*values))
    metadata.extend(original[native.params_offset:native.defaults_offset])
    for i,p in enumerate(PARAMETERS):metadata.extend(struct.pack('<IHH',p,416+i*16,16))
    metadata.extend(original[native.defaults_offset:native.defaults_offset+416])
    for _ in range(4):metadata.extend(struct.pack('<4f',0,0,0,-1))
    globals_end=native.defaults_offset+416
    for kind in ('cb','sampler','texture','uav'):
        for k,pos,values in native.global_resources:
            if k!=kind:continue
            values=list(values)
            if k=='cb' and values[0]==0x64d12851:values[-1]=30
            metadata.extend(struct.pack('<II4H',*values));globals_end=max(globals_end,pos+16)
        if kind=='texture':
            # Global resource slots classify ownership, rather than a DXBC t-register.
            # Like native diffuse/normal/mask, these are material textures (2).
            # 65535 leaves them outside the material binding set in the game.
            for i in range(5):metadata.extend(struct.pack('<II4H',resource_ids[i],name_offsets[i],len(names[i])-1,1,2,0))
    metadata.extend(original[globals_end:native.blobs_offset])
    struct.pack_into('<I',metadata,32,480);struct.pack_into('<H',metadata,36,native.param_count+4)
    struct.pack_into('<H',metadata,46,struct.unpack_from('<H',original,46)[0]+5)
    struct.pack_into('<II',metadata,16,len(metadata),len(metadata)+len(payload))
    out=metadata+payload+original[native.strings_offset:]+b''.join(names);struct.pack_into('<I',out,12,len(out))
    check=Shpk(out);assert check.param_size==480 and check.param_count==native.param_count+4
    assert all(next(v for k,p,v in check.global_resources if k=='texture' and v[0]==id)[4]==2 for id in resource_ids)
    for a,b in zip(native.shaders,check.shaders):
        if a['stage']!='ps' or a['index'] not in {i for i,_ in patched}:assert a['blob']==b['blob']
    gpu_validate_pixel_shaders(patched)
    return bytes(out),{'Parameters':PARAMETERS,'Sampler':SAMPLER,'PaletteSamplers':PALETTES,'PatchedVariants':len(patched),'NativeInstructionsPreserved':True,'GameRendered':False},sources

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    blob,report,sources=build(a.source.read_bytes());a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(blob)
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
