"""Native DXBC compilation, safe token relocation, and ShPk inspection helpers.

The DXBC digest padding follows vkd3d-proton checksum.c (MIT):
Copyright 2022 Hans-Kristian Arntzen for Valve Corporation;
Copyright 2019-2022 Baldur Karlsson; Copyright 2014 Crytek.
See shader-tools-MIT.txt. The MD5 compression implementation is standard MD5.
"""
from pathlib import Path
import ctypes as C
import math
import re
import struct

U32=0xffffffff
LIB=C.WinDLL('d3dcompiler_47.dll')


def blob_bytes(blob):
    table=C.cast(blob,C.POINTER(C.POINTER(C.c_void_p))).contents
    pointer=C.WINFUNCTYPE(C.c_void_p,C.c_void_p)(table[3])
    size=C.WINFUNCTYPE(C.c_size_t,C.c_void_p)(table[4])
    data=C.string_at(pointer(blob),size(blob))
    C.WINFUNCTYPE(C.c_ulong,C.c_void_p)(table[2])(blob)
    return data


def compile_hlsl(text,profile='ps_5_0'):
    src=text.encode();buf=C.create_string_buffer(src);out=C.c_void_p();error=C.c_void_p()
    fn=LIB.D3DCompile;fn.restype=C.c_long
    fn.argtypes=[C.c_void_p,C.c_size_t,C.c_char_p,C.c_void_p,C.c_void_p,C.c_char_p,C.c_char_p,C.c_uint,C.c_uint,C.POINTER(C.c_void_p),C.POINTER(C.c_void_p)]
    hr=fn(buf,len(src),b'aetherstripe.hlsl',None,None,b'main',profile.encode(),1<<15,0,C.byref(out),C.byref(error))
    message=blob_bytes(error).decode(errors='replace') if error else ''
    if hr<0:raise RuntimeError(f'HLSL compile failed 0x{hr&U32:08x}: {message}')
    return blob_bytes(out)


def disassemble(data):
    buf=C.create_string_buffer(data);out=C.c_void_p();fn=LIB.D3DDisassemble
    fn.restype=C.c_long;fn.argtypes=[C.c_void_p,C.c_size_t,C.c_uint,C.c_char_p,C.POINTER(C.c_void_p)]
    hr=fn(buf,len(data),0,None,C.byref(out))
    if hr<0:raise RuntimeError(f'Disassembly failed: 0x{hr&U32:08x}')
    return blob_bytes(out).decode().rstrip('\0')


def dxbc_checksum(container):
    payload=container[20:];length=len(payload);left=length%64;bits=(length*8)&U32;bits2=(bits>>2)|1
    blocks=payload[:length-left];tail=payload[length-left:]
    if left>=56:
        blocks+=tail+b'\x80'+bytes(63-left)
        block=bytearray(64);struct.pack_into('<I',block,0,bits);struct.pack_into('<I',block,60,bits2);blocks+=block
    else:
        padding=bytearray(64-left-4);padding[0]=0x80;struct.pack_into('<I',padding,len(padding)-4,bits2)
        blocks+=struct.pack('<I',bits)+tail+padding
    assert len(blocks)%64==0
    state=[0x67452301,0xefcdab89,0x98badcfe,0x10325476]
    rotations=([7,12,17,22]*4+[5,9,14,20]*4+[4,11,16,23]*4+[6,10,15,21]*4)
    constants=[int(abs(math.sin(i+1))*2**32)&U32 for i in range(64)]
    for offset in range(0,len(blocks),64):
        words=struct.unpack_from('<16I',blocks,offset);a,b,c,d=state
        for i in range(64):
            if i<16:f=(b&c)|(~b&d);g=i
            elif i<32:f=(d&b)|(~d&c);g=(5*i+1)%16
            elif i<48:f=b^c^d;g=(3*i+5)%16
            else:f=c^(b|~d);g=7*i%16
            value=(a+f+constants[i]+words[g])&U32;s=rotations[i]
            rotated=((value<<s)|(value>>(32-s)))&U32
            a,d,c,b=d,c,b,(b+rotated)&U32
        state=[(x+y)&U32 for x,y in zip(state,(a,b,c,d))]
    return struct.pack('<4I',*state)


def chunks(data):
    assert data[:4]==b'DXBC' and struct.unpack_from('<I',data,24)[0]==len(data)
    count=struct.unpack_from('<I',data,28)[0];result=[]
    for off in struct.unpack_from('<'+'I'*count,data,32):
        size=struct.unpack_from('<I',data,off+4)[0];result.append((data[off:off+4],data[off+8:off+8+size]))
    return result


def container(parts):
    header=bytearray(32+4*len(parts));header[:4]=b'DXBC';struct.pack_into('<I',header,20,1);struct.pack_into('<I',header,28,len(parts));payload=bytearray()
    for i,(name,body) in enumerate(parts):
        struct.pack_into('<I',header,32+4*i,len(header)+len(payload));payload.extend(name+struct.pack('<I',len(body))+body)
    out=header+payload;struct.pack_into('<I',out,24,len(out));out[4:20]=dxbc_checksum(out);return bytes(out)


def instructions(shex):
    words=list(struct.unpack('<'+'I'*(len(shex)//4),shex));assert words[1]==len(words)
    result=[];p=2
    while p<len(words):
        n=(words[p]>>24)&127
        if words[p]&0x7ff==53:n=words[p+1]
        assert n>0 and p+n<=len(words),(p,n)
        result.append(words[p:p+n]);p+=n
    return words[0],result


def asm_lines(text):
    lines=[s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith('//')]
    start=next(i for i,s in enumerate(lines) if re.fullmatch(r'[pv]s_5_0',s))
    return lines[start+1:]


def operand_end(words,start):
    token=words[start];p=start+1
    while token&0x80000000:
        token=words[p];p+=1
    token=words[start];kind=(token>>12)&255;dimensions=(token>>20)&3
    for i in range(dimensions):
        representation=(token>>(22+3*i))&7
        if representation==0:p+=1
        elif representation==1:p+=2
        elif representation==2:p=operand_end(words,p)
        elif representation==3:p=operand_end(words,p+1)
        else:raise RuntimeError(f'Unsupported operand index form {representation}')
    if kind in (4,5):
        count=1 if token&3==1 else 4
        p+=count*(2 if kind==5 else 1)
    return p


def operands(instruction):
    p=1;token=instruction[0]
    while token&0x80000000:token=instruction[p];p+=1
    parts=[]
    while p<len(instruction):
        end=operand_end(instruction,p);assert end<=len(instruction)
        parts.append((p,end));p=end
    return parts


def register_operand(register,write_mask=None,swizzle=(0,1,2,3)):
    token=2|(1<<20)
    if write_mask is not None:token|=write_mask<<4
    else:token|=4|(sum(v<<(2*i) for i,v in enumerate(swizzle))<<4)
    return [token,register]


def move(destination,source):
    words=[0]+destination+source;words[0]=(len(words)<<24)|54;return words


def gpu_validate_pixel_shaders(blobs):
    """Create shaders on a software D3D11 device; this does not touch the game."""
    dll=C.WinDLL('d3d11.dll');fn=dll.D3D11CreateDevice
    fn.restype=C.c_long;fn.argtypes=[C.c_void_p,C.c_uint,C.c_void_p,C.c_uint,C.c_void_p,C.c_uint,C.c_uint,C.POINTER(C.c_void_p),C.POINTER(C.c_uint),C.POINTER(C.c_void_p)]
    device=C.c_void_p();context=C.c_void_p();level=C.c_uint()
    hr=fn(None,5,None,0,None,0,7,C.byref(device),C.byref(level),C.byref(context))
    if hr<0:raise RuntimeError(f'WARP device creation: 0x{hr&U32:08x}')
    table=C.cast(device,C.POINTER(C.POINTER(C.c_void_p))).contents
    create=C.WINFUNCTYPE(C.c_long,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.POINTER(C.c_void_p))(table[15])
    try:
        for i,data in blobs:
            buf=C.create_string_buffer(data);shader=C.c_void_p();hr=create(device,buf,len(data),None,C.byref(shader))
            if hr<0:raise RuntimeError(f'Pixel shader {i} rejected by D3D11: 0x{hr&U32:08x}')
            vt=C.cast(shader,C.POINTER(C.POINTER(C.c_void_p))).contents;C.WINFUNCTYPE(C.c_ulong,C.c_void_p)(vt[2])(shader)
    finally:
        for obj in (context,device):
            vt=C.cast(obj,C.POINTER(C.POINTER(C.c_void_p))).contents;C.WINFUNCTYPE(C.c_ulong,C.c_void_p)(vt[2])(obj)


class Shpk:
    def __init__(self,data):
        self.data=data;assert data[:4]==b'ShPk';self.version=struct.unpack_from('<I',data,4)[0];assert self.version==0xe01
        self.blobs_offset,self.strings_offset,nv,np=struct.unpack_from('<4I',data,16)
        self.param_size=struct.unpack_from('<I',data,32)[0];self.param_count,self.has_defaults=struct.unpack_from('<2H',data,36)
        nc=struct.unpack_from('<I',data,40)[0];ns,nt=struct.unpack_from('<2H',data,44);nu=struct.unpack_from('<I',data,48)[0]
        nsystem,nscene,nmaterial,nnodes=struct.unpack_from('<4I',data,52);nh,nd,ng=struct.unpack_from('<3I',data,72);p=88;self.shaders=[]
        for stage,count in [('vs',nv),('ps',np),('hs',nh),('ds',nd),('gs',ng)]:
            for i in range(count):
                descriptor=p;off,size=struct.unpack_from('<II',data,p);counts=struct.unpack_from('<4H',data,p+8);p+=20
                resources=[]
                for kind,count in zip(('cb','sampler','uav','texture'),counts):
                    for _ in range(count):
                        values=struct.unpack_from('<II4H',data,p);resources.append((kind,p,values));p+=16
                extra=8 if stage=='vs' else 0
                self.shaders.append({'stage':stage,'index':i,'descriptor':descriptor,'offset':off,'size':size,'resources':resources,'extra':extra,'blob':data[self.blobs_offset+off+extra:self.blobs_offset+off+size]})
        self.params_offset=p;p+=8*self.param_count;self.defaults_offset=p
        p+=self.param_size if self.has_defaults else 0
        self.global_resources=[]
        for kind,count in [('cb',nc),('sampler',ns),('texture',nt),('uav',nu)]:
            for _ in range(count):self.global_resources.append((kind,p,struct.unpack_from('<II4H',data,p)));p+=16
        p+=8*nsystem+8*nscene
        material=list(struct.iter_unpack('<II',data[p:p+8*nmaterial]));p+=8*nmaterial+8;self.face_indices=set();self.hro_indices=set()
        for _ in range(nnodes):
            npass=struct.unpack_from('<I',data,p+4)[0];p+=32+4*nsystem+4*nscene
            keys=dict(zip((x[0] for x in material),struct.unpack_from('<'+'I'*nmaterial,data,p)));p+=4*nmaterial+8
            passes=list(struct.iter_unpack('<6I',data[p:p+24*npass]));p+=24*npass
            if keys[0x380caed0]==0xf5673524:self.face_indices.update(row[2] for row in passes)
            if keys[0x380caed0]==0x57ff3b64:self.hro_indices.update(row[2] for row in passes)


if __name__=='__main__':
    sample=compile_hlsl('float4 main():SV_Target{return float4(1,0,0,1);}')
    assert dxbc_checksum(sample)==sample[4:20]
    rebuilt=container(chunks(sample));assert dxbc_checksum(rebuilt)==rebuilt[4:20]
    gpu_validate_pixel_shaders([(0,sample),(1,rebuilt)])
    root=Path(__file__).resolve().parent;shpk=Shpk((root/'source/shader/sm5/shpk/skin.shpk').read_bytes())
    for s in shpk.shaders:assert dxbc_checksum(s['blob'])==s['blob'][4:20]
    print('DXBC checksum verified on every native shader; D3D11 accepted compiled and reconstructed containers.')
    print('Native FACE pixel variants',len(shpk.face_indices),'HRO variants',len(shpk.hro_indices))
