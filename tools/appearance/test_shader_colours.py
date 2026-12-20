"""Execute production overlay HLSL on D3D11 WARP and compare source texture paint.

The compute entry only supplies UV/native inputs and reads back RGB. SampleLevel
at LOD zero replaces pixel-only SampleBias; blend code is the production helper.
Run on Windows: python tools/appearance/test_shader_colours.py
"""
import ctypes as C
import unittest
import hashlib,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from build_shader import helper
from shader_tools import compile_hlsl,operands
from patch_helpers import relocate

compile_hlsl=lru_cache(maxsize=64)(compile_hlsl)

P=C.c_void_p;U=C.c_uint;F=C.c_float

class BufferDesc(C.Structure):
    _fields_=[(name,U) for name in ('size','usage','bind','access','misc','stride')]
class TextureDesc(C.Structure):
    _fields_=[(name,U) for name in ('width','height','mips','array','format','samples','quality','usage','bind','access','misc')]
class Initial(C.Structure):
    _fields_=[('data',P),('pitch',U),('slice',U)]
class Mapped(C.Structure):
    _fields_=[('data',P),('pitch',U),('depth',U)]
class SamplerDesc(C.Structure):
    _fields_=[('filter',U),('u',U),('v',U),('w',U),('bias',F),('anisotropy',U),('comparison',U),('border',F*4),('minlod',F),('maxlod',F)]

class Warp:
    def __init__(self):
        self.objects=[];self.device=P();self.context=P();level=U()
        fn=C.WinDLL('d3d11.dll').D3D11CreateDevice
        fn.argtypes=[P,U,P,U,P,U,U,C.POINTER(P),C.POINTER(U),C.POINTER(P)];fn.restype=C.c_long
        self.check(fn(None,5,None,0,None,0,7,C.byref(self.device),C.byref(level),C.byref(self.context)))
    @staticmethod
    def check(hr):
        if hr<0:raise RuntimeError(f'D3D11 failed: 0x{hr&0xffffffff:08x}')
    @staticmethod
    def call(obj,index,restype,args,*values):
        table=C.cast(obj,C.POINTER(C.POINTER(P))).contents
        return C.WINFUNCTYPE(restype,P,*args)(table[index])(obj,*values)
    def create(self,index,args,*values):
        obj=P();self.check(self.call(self.device,index,C.c_long,[*args,C.POINTER(P)],*values,C.byref(obj)))
        self.objects.append(obj);return obj
    def buffer(self,data,bind=4,usage=0,access=0,misc=0,stride=0):
        raw=C.create_string_buffer(data);desc=BufferDesc(len(data),usage,bind,access,misc,stride);initial=Initial(C.cast(raw,P),0,0)
        return self.create(3,[P,P],C.byref(desc),None if usage==3 else C.byref(initial))
    def texture(self,data):
        data=np.ascontiguousarray(data,dtype=np.float32);raw=C.create_string_buffer(data.tobytes())
        desc=TextureDesc(len(data),1,1,1,2,1,0,0,8,0,0);initial=Initial(C.cast(raw,P),data.nbytes,0)
        texture=self.create(5,[P,P],C.byref(desc),C.byref(initial))
        return self.create(7,[P,P],texture,None)
    def evaluate(self,paint,base,masks,palettes,material,custom,native,decal=None,source_override=None,missing=()):
        n=len(base);source=source_override if source_override is not None else helper(0,1,2,0,0,1,paint)[3]
        source=source.replace('float3 main(float2 uv:TEXCOORD0, float3 nativeColor:COLOR0'+('' if paint else ', float4 decalData:COLOR1')+'):SV_Target0','float3 compose(float2 uv, float3 nativeColor'+('' if paint else ', float4 decalData')+')')
        extra='' if paint else ',decals[id.x]'
        source=source.replace('.SampleBias(normalSampler,uv,bias)','.SampleLevel(normalSampler,uv,0)')
        source+=f"\nStructuredBuffer<float4> inputs:register(t6); StructuredBuffer<float4> decals:register(t7); RWStructuredBuffer<float4> output:register(u0); [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) {{ output[id.x]=float4(compose(float2((id.x+.5)/{n},.5),inputs[id.x].rgb{extra}),1); }}"
        blob=compile_hlsl(source,'cs_5_0');raw=C.create_string_buffer(blob)
        shader=self.create(18,[P,C.c_size_t,P],raw,len(blob),None)
        srvs=[P() if i in missing else self.texture(x) for i,x in enumerate([base,masks,*palettes])]
        inp=self.buffer(np.asarray(native,np.float32).tobytes(),8,misc=64,stride=16)
        srvs.append(self.create(7,[P,P],inp,None))
        if decal is None:decal=np.column_stack((np.asarray(native)[:,:3],np.zeros(n)))
        dec=self.buffer(np.asarray(decal,np.float32).tobytes(),8,misc=64,stride=16)
        srvs.append(self.create(7,[P,P],dec,None))
        out=self.buffer(bytes(n*16),128,misc=64,stride=16);uav=self.create(8,[P,P],out,None)
        staging=self.buffer(bytes(n*16),0,usage=3,access=0x20000)
        constants=[self.buffer(np.asarray(x,np.float32).tobytes()) for x in [material,custom,np.zeros((1,4))]]
        desc=SamplerDesc(0,3,3,3,0,1,1,(F*4)(0,0,0,0),0,3.402823e38)
        sampler=self.create(23,[P],C.byref(desc))
        self.call(self.context,67,None,[U,U,C.POINTER(P)],0,len(srvs),(P*len(srvs))(*srvs))
        self.call(self.context,68,None,[U,U,C.POINTER(P),P],0,1,(P*1)(uav),None)
        self.call(self.context,69,None,[P,P,U],shader,None,0)
        self.call(self.context,70,None,[U,U,C.POINTER(P)],0,1,(P*1)(sampler))
        self.call(self.context,71,None,[U,U,C.POINTER(P)],0,3,(P*3)(*constants))
        self.call(self.context,41,None,[U,U,U],n,1,1)
        self.call(self.context,68,None,[U,U,C.POINTER(P),P],0,1,(P*1)(None),None)
        self.call(self.context,47,None,[P,P],staging,out)
        mapped=Mapped();self.check(self.call(self.context,14,C.c_long,[P,U,U,U,P],staging,0,1,0,C.byref(mapped)))
        result=np.frombuffer(C.string_at(mapped.data,n*16),np.float32).reshape(n,4).copy()
        self.call(self.context,15,None,[P,U],staging,0)
        return result[:,:3]
    def close(self):
        self.call(self.context,110,None,[]) # ClearState releases bound references.
        for obj in reversed([self.device,self.context,*self.objects]):self.call(obj,2,U,[])


def linear(rgb):
    rgb=np.asarray(rgb);return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)

class ShaderColours(unittest.TestCase):
    def setUp(self):self.gpu=Warp()
    def tearDown(self):self.gpu.close()
    def inputs(self,n):
        base=np.ones((n,4),np.float32);base[:,:3]=np.random.default_rng(47).uniform(.05,1,(n,3))
        masks=np.zeros((n,4),np.float32);masks[:,0]=np.linspace(0,1,n)
        palettes=[np.zeros((n,4),np.float32) for _ in range(4)]
        mat=np.zeros((30,4),np.float32);mat[0]=[.8,.65,.5,1];mat[26:30,3]=-1
        custom=np.zeros((7,4),np.float32);custom[2,:3]=[.12,.3,.55];custom[3,:3]=[.65,.2,.4]
        native=base.copy();return base,masks,palettes,mat,custom,native
    def test_baked_skin_matches_shader_at_texel_centres(self):
        # Execute the production C# baker and both shader passes. A synthetic
        # native skin stage isolates tint compensation from lighting and tiles.
        import subprocess
        root=Path(__file__).resolve().parents[2]
        output=subprocess.check_output(['dotnet','run','--project','tools/appearance-check/Check.csproj',
            '-c','Release','--','--bake-samples'],cwd=root,text=True)
        rows=json.loads(output.strip().splitlines()[-1])
        def values(name):return np.asarray([r[name] for r in rows],np.float32)/255
        n=len(rows)
        base,masks,palettes,mat,custom,native=self.inputs(n)
        base[:]=values('rgb');masks[:]=values('mask');palettes[2][:]=values('palette')
        mat[26:30]=[[.34,.54,.1,0],[0,0,0,1],[1,1,1,3],[0,0,0,2]]
        custom[2,:3]=[.01,.3,.68];custom[3,:3]=[.92,.8,.3]
        skin=np.array([.05,.2,.8],np.float32)
        painted=self.gpu.evaluate(True,base,masks,palettes,mat,custom,base)
        original=painted**2*(1+(skin-1)*values('normal')[:,None])
        baked=values('baked')[:,:3]**2*(1+(skin-1)*values('tint')[:,None])
        for alpha in [0.,.35,1.]:
            native[:,:3]=original*(1-alpha)+.15*alpha
            expected=self.gpu.evaluate(False,base,masks,palettes,mat,custom,native,
                decal=np.column_stack((original,np.full(n,alpha))))
            actual=baked*(1-alpha)+.15*alpha
            np.testing.assert_allclose(np.sqrt(actual),np.sqrt(expected),rtol=0,atol=1/255)

    def test_actual_aetherstripe_reference_outputs_on_face_and_body(self):
        root=Path(__file__).resolve().parents[2]
        report=json.loads((root/'docs/aetherstripe-reference-validation.json').read_text())
        reference_path=Path(__file__).parent/'reference/aetherstripe_linked_colour.hlsl'
        self.assertEqual(hashlib.sha256(reference_path.read_bytes()).hexdigest(),report['ReferenceHlslSha256'])
        reference=reference_path.read_text().replace('nativeFaceColor','nativeColor')
        self.assertEqual(len(report['Checks']),8)
        for row in report['Checks']:
            pixels=np.array(row['Pixels'],np.float32);n=len(pixels)
            old=np.ones((n,4),np.float32);old[:,:3]=pixels[:,:3]/255
            current=old.copy();current[:,:3]=pixels[:,3:6]/255
            old_masks=np.zeros_like(old);old_masks[:,3]=pixels[:,6]
            masks=np.zeros_like(old);masks[:,0]=pixels[:,7]
            palettes=[np.zeros_like(old) for _ in range(4)]
            mat=np.zeros((30,4),np.float32);mat[0]=1;mat[26:,3]=-1;mat[26,0]=2;mat[26,3]=2
            errors=[]
            for pink in [[.6,.28,.46],[.3,.22,.26],[.8,.65,.72]]:
                custom=np.zeros((7,4),np.float32);custom[3,:3]=pink
                for skin in [[.85,.65,.55],[.45,.28,.2]]:
                    old_native=old.copy();old_native[:,:3]=old[:,:3]**2*np.array(skin)
                    native=current.copy();native[:,:3]=current[:,:3]**2*np.array(skin)
                    expected=self.gpu.evaluate(True,old,old_masks,palettes,mat,custom,old_native,source_override=reference)
                    actual=self.gpu.evaluate(False,current,masks,palettes,mat,custom,native)
                    errors.append(np.abs(np.sqrt(np.maximum(actual,0))-np.sqrt(np.maximum(expected,0)))*255)
            self.assertLess(np.concatenate(errors).mean(),2.5,row['Material'])

    def test_compiled_inputs_cannot_confuse_decal_opacity_with_mirrored_uvs(self):
        body,_,_,_=helper(0,1,2,0,0,1,False)
        relocated=relocate(body,100,101,103,{2:102})
        inputs=0
        for instruction in relocated:
            for start,end in operands(instruction):
                token=instruction[start]
                if (token>>12)&255!=1:continue
                inputs+=1
                self.assertEqual(instruction[start+1],2)
                # The only remaining native input is diffuse UV.xy. In the
                # regression, opacity was packed into v0.z and became UV.z.
                self.assertTrue(all(((token>>(4+2*c))&3)<2 for c in range(4)))
        self.assertGreater(inputs,0)

    def test_fixed_clan_colours_match_painted_diffuse_at_every_opacity(self):
        for rgb in [(149,101,86),(133,89,75),(125,106,108),(161,128,126),(153,129,125),(201,179,170),(0,0,0),(255,255,255)]:
            args=self.inputs(257);base,masks,palettes,mat,custom,native=args
            ink=np.asarray(rgb)/255;mat[26,:3]=linear(ink);mat[26,3]=0
            result=self.gpu.evaluate(True,*args)
            expected=base[:,:3]*(1-masks[:,:1])+ink*masks[:,:1]
            np.testing.assert_allclose(result,expected,atol=2e-6,rtol=0)
    def test_palette_and_multiple_fixed_layers_compose_as_texture_paint(self):
        args=self.inputs(257);base,masks,palettes,mat,custom,native=args
        expected=base[:,:3].copy()
        for i in range(4):
            masks[:,i]=np.roll(masks[:,0],i*37);palettes[i][:,:3]=np.random.default_rng(i).uniform(0,1,(257,3));palettes[i][:,3]=1;mat[26+i,3]=3
            expected=expected*(1-masks[:,i:i+1])+palettes[i][:,:3]*masks[:,i:i+1]
        np.testing.assert_allclose(self.gpu.evaluate(True,*args),expected,atol=2e-6,rtol=0)
    def test_filtered_palette_edges_recover_ink_without_dark_fringes(self):
        args=self.inputs(257);base,masks,palettes,mat,custom,native=args;mat[26,3]=3
        ink=np.array([.8,.3,.6]);coverage=np.linspace(0,1,257)
        # A filtered boundary between ink and transparent background contains
        # premultiplied RGB and coverage, rather than diluted straight RGB.
        palettes[0][:,:3]=ink*coverage[:,None];palettes[0][:,3]=coverage
        expected=base[:,:3]*(1-masks[:,:1])+ink*masks[:,:1]
        np.testing.assert_allclose(self.gpu.evaluate(True,*args),expected,atol=2e-6,rtol=0)

    def test_hair_legacy_highlights_and_disabled_preserve_native_behaviour(self):
        for mode in [-1,1,2]:
            args=self.inputs(257);base,masks,palettes,mat,custom,native=args;mat[26,3]=mode
            np.testing.assert_allclose(self.gpu.evaluate(True,*args),base[:,:3],atol=2e-6,rtol=0)
            native[:,:3]=np.random.default_rng(18).uniform(0,1,(257,3))
            if mode==-1:expected=native[:,:3]
            else:
                ink=custom[2 if mode==1 else 3,:3];shading=base[:,:3]**2
                expected=native[:,:3]*(1-masks[:,:1])+ink*shading*masks[:,:1]
            np.testing.assert_allclose(self.gpu.evaluate(False,*args),expected,atol=2e-6,rtol=0)
    def test_mixed_layer_order_covers_earlier_hair_with_later_fixed_ink(self):
        for modes in [(1,3),(3,1),(2,0),(0,2),(1,3,2,0)]:
            args=self.inputs(257);base,masks,palettes,mat,custom,native=args
            native[:,:3]=np.random.default_rng(23).uniform(0,1,(257,3))
            expected=native[:,:3].copy();shading=base[:,:3]**2
            for i,mode in enumerate(modes):
                mat[26+i,3]=mode;masks[:,i]=np.linspace(0,1,257)
                # A palette layer must provide valid premultiplied artwork.
                if mode==3:palettes[i][:]=[.2,.3,.4,1]
                target=custom[2 if mode==1 else 3,:3]*shading if mode in [1,2] else native[:,:3]
                expected=expected*(1-masks[:,i:i+1])+target*masks[:,i:i+1]
            np.testing.assert_allclose(self.gpu.evaluate(False,*args),expected,atol=2e-6,rtol=0)

    def test_face_and_body_use_aetherstripe_highlights_calculation(self):
        for mode in [2,4]:
            args=self.inputs(257);base,masks,palettes,mat,custom,native=args
            masks[:,0]=1;mat[26,3]=mode;custom[3,:3]=[.6,.28,.46]
            np.testing.assert_allclose(self.gpu.evaluate(False,*args),custom[3,:3]*base[:,:3]**2,atol=2e-6,rtol=0)

    def test_native_decals_remain_visible_over_opaque_dynamic_layers(self):
        for mode in [1,2,4]:
            args=self.inputs(257);base,masks,palettes,mat,custom,native=args
            mat[26,3]=mode;masks[:,0]=1
            coverage=np.linspace(0,1,257)[:,None];colour=np.array([.08,.04,.03]);under=native[:,:3].copy()
            native[:,:3]=under*(1-coverage)+colour*coverage
            decal=np.column_stack((under,coverage))
            actual=self.gpu.evaluate(False,*args,decal=decal)
            shade=base[:,:3]**2
            expected=custom[2 if mode==1 else 3,:3]*shade*(1-coverage)+colour*coverage
            np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)

    def test_fixed_finish_keeps_native_skin_and_lipstick(self):
        for mode in [0,3]:
            args=self.inputs(257);args[3][26,3]=mode
            args[5][:,:3]=np.random.default_rng(23).uniform(0,1,(257,3))
            np.testing.assert_array_equal(self.gpu.evaluate(False,*args),args[5][:,:3])

    def test_missing_resources_fall_back_to_skin_instead_of_white(self):
        for paint in [True,False]:
            for mode in [0,1,2,3,4]:
                args=self.inputs(17);args[3][26,3]=mode
                expected=args[0 if paint else 5][:,:3]
                np.testing.assert_allclose(self.gpu.evaluate(paint,*args,missing=(1,)),expected,atol=2e-6,rtol=0)
                if mode==3:
                    np.testing.assert_allclose(self.gpu.evaluate(paint,*args,missing=(2,)),expected,atol=2e-6,rtol=0)
                if not paint and mode in [1,2,4]:
                    np.testing.assert_allclose(self.gpu.evaluate(paint,*args,missing=(0,)),expected,atol=2e-6,rtol=0)

    def test_bad_palette_samples_never_generate_extreme_colour(self):
        bad=[[1,1,1,0],[1,1,1,1e-7],[.003,.003,.003,1e-7],[float('nan'),0,0,1],[float('inf'),0,0,1],[-1,0,0,1],[1,1,1,2]]
        for paint in [True,False]:
            for pixel in bad:
                args=self.inputs(17);args[3][26,3]=3;args[2][0][:]=pixel
                expected=args[0 if paint else 5][:,:3]
                result=self.gpu.evaluate(paint,*args)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(result,expected,atol=2e-6,rtol=0)

    def test_disabled_and_other_colour_modes_ignore_poisoned_palettes(self):
        for paint in [True,False]:
            for mode in [-1,0,1,2,4]:
                args=self.inputs(17);args[3][26,:]=[.1,.2,.3,mode]
                expected=self.gpu.evaluate(paint,*args)
                for palette in args[2]:palette[:]=[float('nan'),float('inf'),1,0]
                np.testing.assert_allclose(self.gpu.evaluate(paint,*args),expected,atol=2e-6,rtol=0)

    def test_missing_palette_does_not_erase_an_earlier_linked_layer_or_tattoo(self):
        args=self.inputs(17);args[3][26,3]=2;args[3][27,3]=3;args[1][:,1]=1
        alpha=np.linspace(0,1,17)[:,None];under=args[5][:,:3].copy();tattoo=np.array([.08,.04,.03])
        args[5][:,:3]=under*(1-alpha)+tattoo*alpha;decal=np.column_stack((under,alpha))
        args[3][27,3]=-1;expected=self.gpu.evaluate(False,*args,decal=decal)
        args[3][27,3]=3
        np.testing.assert_allclose(self.gpu.evaluate(False,*args,decal=decal,missing=(3,)),expected,atol=2e-6,rtol=0)

    def test_invalid_masks_and_bias_leave_skin_unchanged(self):
        for paint in [True,False]:
            for bad in [float('nan'),float('inf')]:
                args=self.inputs(17);args[3][26,3]=2 if not paint else 0
                expected=args[0 if paint else 5][:,:3]
                args[1][:,0]=bad
                np.testing.assert_allclose(self.gpu.evaluate(paint,*args),expected,atol=2e-6,rtol=0)
                args[1][:,0]=1;args[3][16,0]=bad
                np.testing.assert_allclose(self.gpu.evaluate(paint,*args),expected,atol=2e-6,rtol=0)

    def test_mask_coverage_is_bounded_and_invalid_layer_controls_are_isolated(self):
        for paint in [True,False]:
            args=self.inputs(17);args[3][26,:]=[.1,.2,.3,0 if paint else 2]
            for coverage,bounded in [(-3,0),(4,1)]:
                args[1][:,0]=bounded;expected=self.gpu.evaluate(paint,*args)
                args[1][:,0]=coverage
                np.testing.assert_allclose(self.gpu.evaluate(paint,*args),expected,atol=2e-6,rtol=0)
            args[1][:,0]=.5;expected=self.gpu.evaluate(paint,*args)
            args[1][:,1]=1
            for invalid in [[0,0,0,float('nan')],[float('nan'),0,0,0],[float('inf'),0,0,0]]:
                args[3][27,:]=invalid
                np.testing.assert_allclose(self.gpu.evaluate(paint,*args),expected,atol=2e-6,rtol=0)

if __name__=='__main__':unittest.main(verbosity=2)
