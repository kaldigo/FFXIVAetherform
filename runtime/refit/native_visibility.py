"""Native item visibility facts for analysis; no outfit names or item selectors."""
import re,struct
import numpy as np


def imc_entry(data,variant,part):
    if len(data)<4:raise ValueError('Truncated IMC header')
    count,part_mask=struct.unpack_from('<HH',data)
    parts=[i for i in range(16) if part_mask&(1<<i)]
    if len(data)!=4+6*(count+1)*len(parts):raise ValueError('IMC length does not match its native part table')
    if part not in parts or not 0<=variant<=count:raise ValueError('IMC item address is outside the native table')
    material,decal,attribute_sound,vfx,animation=struct.unpack_from('<BBHBB',data,4+6*(variant*len(parts)+parts.index(part)))
    return dict(material=material,decal=decal,variantMask=attribute_sound&1023,sound=attribute_sound>>10,vfx=vfx,animation=animation)


def variant_visible(attribute_names,submesh_masks,variant_mask):
    """All required native variant letters must be on; other tags stay visible.

    Attribute table indices and IMC letter bits are different address spaces.
    Nonvariant tags require a separate equipment/character visibility context;
    this function deliberately makes no claim that those parts are hidden.
    """
    masks=np.asarray(submesh_masks,dtype=np.uint32);visible=np.ones(len(masks),bool)
    for index,name in enumerate(attribute_names):
        match=re.fullmatch(r'atr_[a-z]v_([a-j])',name)
        if match and not variant_mask&(1<<(ord(match[1])-ord('a'))):visible&=(masks&(np.uint32(1)<<np.uint32(index)))==0
    return visible
