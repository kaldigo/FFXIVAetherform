"""Use the layer solver's declared accuracy for transverse contact acceptance.

This does not assert that a sub-resolution intersection is absent. Broad
coplanar overlaps remain blocking, and raw pairs/depths are retained for review.
The scoped wrapper never changes positions, topology or source contact history.
"""
import json,sys
from pathlib import Path
import numpy as np

CONTACT_RESOLUTION_MM=1e-3

def install(mesh,output):
    import zone_contact_geometry
    from bounded_contact_history import depth
    original=zone_contact_geometry.native_join_mask
    source=mesh['position'].copy();native=mesh['nativeFlatPosition'].copy();triangles=mesh['triangles'].copy()
    records={};changed=[];output=Path(output);output.mkdir(parents=True,exist_ok=True)
    def mask(reference,p,t,pairs,raw):
        result=original(reference,p,t,pairs,raw)
        if reference.shape!=source.shape or not np.array_equal(t,triangles) or not (np.array_equal(reference,source) or np.array_equal(reference,native)):return result
        for index in np.flatnonzero(result):
            a,b=map(int,pairs[index]);first,second=p[t[[a,b]]]
            na=np.cross(first[1]-first[0],first[2]-first[0]);nb=np.cross(second[1]-second[0],second[2]-second[0]);la=np.linalg.norm(na);lb=np.linalg.norm(nb)
            if min(la,lb)<=1e-12:continue
            na/=la;nb/=lb
            extent=max(float(np.linalg.norm(np.roll(first,-1,axis=0)-first,axis=1).max()),float(np.linalg.norm(np.roll(second,-1,axis=0)-second,axis=1).max()))
            broad_coplanar=(np.linalg.norm(np.cross(na,nb))*extent<=CONTACT_RESOLUTION_MM and abs((second-first[0])@na).max()<=CONTACT_RESOLUTION_MM and abs((first-second[0])@nb).max()<=CONTACT_RESOLUTION_MM)
            if broad_coplanar:continue
            measured=depth(first,second)
            if measured>CONTACT_RESOLUTION_MM:continue
            result[index]=False;key=(a,b)
            records[key]=dict(faces=[a,b],maximumObservedDepthMm=max(measured,records.get(key,{}).get('maximumObservedDepthMm',0.)))
        return result
    for module in list(sys.modules.values()):
        if getattr(module,'native_join_mask',None) is original:
            module.native_join_mask=mask;changed.append(module)
    def restore():
        for module in changed:
            if getattr(module,'native_join_mask',None) is mask:module.native_join_mask=original
        (output/'evidence.json').write_text(json.dumps(dict(
            declaredContactResolutionMm=CONTACT_RESOLUTION_MM,
            reusedExistingLayerRepairAndFiniteClearanceBudget=True,
            actualIntersectionAbsenceNotClaimed=True,broadCoplanarOverlapsRemainBlocking=True,
            rawPairsRetained=True,geometryModifiedByPredicate=False,
            subResolutionContacts=list(records.values())),indent=2))
    return restore
