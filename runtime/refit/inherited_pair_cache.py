"""Move the existing inherited-contact mask before expensive intersection tests."""
import json
from pathlib import Path
import numpy as np

def configure(cache,native_faces,source_pairs):
    native=np.asarray(native_faces,dtype=np.int64)
    factor=int(native.max(initial=0))+1
    if factor>=2**31:raise ValueError('Native face IDs exceed safe pair-key range')
    keys=np.asarray(sorted({min(int(a),int(b))*factor+max(int(a),int(b)) for a,b in source_pairs}),dtype=np.int64)
    old=getattr(cache,'inheritedNativeFaces',None)
    if old is not None:
        if not np.array_equal(old,native) or not np.array_equal(cache.inheritedPairKeys,keys):
            raise ValueError('Inherited cache filter belongs to a different source')
        return
    cache.inheritedNativeFaces=native.copy();cache.inheritedPairFactor=factor;cache.inheritedPairKeys=keys
    cache.reference=None;cache.disabled=False

def filter_pairs(cache,ia,ib):
    native=getattr(cache,'inheritedNativeFaces',None)
    if native is None:return ia,ib
    a,b=native[ia],native[ib];keys=np.minimum(a,b)*cache.inheritedPairFactor+np.maximum(a,b)
    ordered=cache.inheritedPairKeys;at=np.searchsorted(ordered,keys)
    inherited=np.zeros(len(keys),bool)
    valid=at<len(ordered);inherited[valid]=ordered[at[valid]]==keys[valid]
    keep=(a!=b)&~inherited
    return ia[keep],ib[keep]

def overlay(destination):
    file=Path(destination)/'zone_skin_clearance.py';code=file.read_text()
    marker="    cloth_source=context['sourceClothingContactKeys']"
    assert code.count(marker)==1
    code=code.replace(marker,marker+"\n    from inherited_pair_cache import configure as configure_inherited_cache\n    configure_inherited_cache(pair_cache,native[cf],cloth_source)")
    file.write_text(code)
