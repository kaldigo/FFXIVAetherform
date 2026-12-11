"""Token relocation helpers from Aetherstripe's face shader extension."""
import re
from shader_tools import operands

def binding(text,name,kind):
    pattern=r'^// '+re.escape(name)+r'\s+.*?\s'+kind+r'(\d+)\s+1\s*$'
    m=re.search(pattern,text,re.M)
    if not m:raise RuntimeError(f'Missing binding {name}/{kind}')
    return int(m[1])


def relocate(body,base_register,result_register,temp_start,extra_inputs=None):
    relocated=[]
    for code in body:
        out=code.copy()
        for start,end in operands(out):
            token=out[start];kind=(token>>12)&255
            if kind not in (0,1,2):continue
            assert ((token>>20)&3)==1 and ((token>>22)&7)==0
            register=start+1;extension=token
            while extension&0x80000000:
                extension=out[register];register+=1
            if kind==0:out[register]+=temp_start
            elif kind==1:
                input_index=out[register]
                if input_index==0:out[register]=2 # Native face UV is v2.xy.
                elif input_index==1:
                    out[start]&=~(255<<12);out[register]=base_register
                elif extra_inputs is not None and input_index in extra_inputs:
                    out[start]&=~(255<<12);out[register]=extra_inputs[input_index]
                else:raise RuntimeError('Unexpected helper input')
            else:
                assert out[register]==0
                out[start]&=~(255<<12);out[register]=result_register
        relocated.append(out)
    return relocated

