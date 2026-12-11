"""Retain source-proven native contacts when curved scaffolds diverge."""
import numpy as np
from physical_contact_resolution import CONTACT_RESOLUTION_MM

def reference_offsets(mesh):
    vertices=mesh['boundarySpacingVertex'];weights=mesh['boundarySpacingWeight']
    result=np.einsum('ni,nij->nj',weights,mesh['position'][vertices])
    if 'nativeFlatPosition' not in mesh:return result,np.empty(0,int)
    flat=mesh['nativeFlatPosition'];declared=mesh['boundarySpacingOffset'];rows=[]
    for row,(ids,w) in enumerate(zip(vertices,weights)):
        a=np.unique(ids[w>1e-12]);b=np.unique(ids[w<-1e-12])
        if len(a)!=1 or len(b)!=1:continue
        if abs(w[w>0].sum()-1)>1e-10 or abs(w[w<0].sum()+1)>1e-10:continue
        native=flat[int(a[0])]-flat[int(b[0])]
        if np.linalg.norm(native)>CONTACT_RESOLUTION_MM:continue
        if np.linalg.norm(native-declared[row])>1e-8:continue
        result[row]=declared[row];rows.append(row)
    return result,np.asarray(rows,int)
