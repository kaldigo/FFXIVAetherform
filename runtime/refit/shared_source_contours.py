"""Keep recorded skin-to-clothing joins coherent after carrier preparation.

Render-copy correspondence is handled separately by the physical-sheet stage.
It must not cause unrelated source cloth layers to be realigned here.
"""
import numpy as np
from static_contour_policy import policy_pairs,skin_vertices
from dense_physical_sheet_coherence_v13 import align

def restore(mesh,canonical=None):
    pairs,_=policy_pairs(mesh);groups=[]
    parent=np.arange(len(mesh['position']))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    for group in [*groups,*pairs]:
        for vertex in group[1:]:parent[root(int(vertex))]=root(int(group[0]))
    members={}
    for vertex in range(len(parent)):members.setdefault(root(vertex),[]).append(vertex)
    groups=[np.asarray(values,int) for values in members.values() if len(values)>1]
    if not groups:return dict(mesh),dict(adopted=True,groups=0,verifiedStaticSourcePairs=len(pairs),maximumMovementMm=0.)
    locked=skin_vertices(mesh);locked[np.asarray(mesh['fixedNativeVertex'],int)]=True
    result,audit=align(mesh,groups,locked)
    if not audit['adopted']:raise ValueError('Shared source contours cannot be restored without changing protected controls or reversing geometry')
    # Sparse arithmetic may leave roundoff on controls; their stored source
    # values remain the authority. The alignment already bounded that error.
    result['position'][locked]=mesh['position'][locked]
    np.testing.assert_array_equal(result['position'][locked],mesh['position'][locked])
    audit['verifiedStaticSourcePairs']=len(pairs)
    return result,audit
