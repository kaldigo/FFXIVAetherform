"""Close temporary collision patches across proven native physical copies.

UV/skin locks remain exact. A temporary patch boundary must not freeze a second
render copy of a point that the same patch is trying to move.
"""
import json
from pathlib import Path
import numpy as np

def close_controls(controls,exact,groups):
    result=np.array(controls,dtype=bool,copy=True);exact=np.asarray(exact,bool)
    if result.shape!=exact.shape:raise ValueError('Mismatched collision control masks')
    freed=0;changed=0
    for group in groups:
        if exact[group].any() or result[group].all():continue
        count=int(result[group].sum())
        if count:result[group]=False;freed+=count;changed+=1
    if np.any(exact & ~result):raise ValueError('Physical patch closure lost an exact lock')
    return result,dict(releasedTemporaryLocks=freed,expandedPhysicalGroups=changed)

def install(correspondence,output):
    import zone_layers,zone_skin_clearance,zone_refit
    from dense_physical_sheet_points import groups as physical_groups
    dest=Path(output);dest.mkdir(exist_ok=True,parents=True);groups=[];events=[]
    original_refit=zone_refit.refit;original=zone_skin_clearance.enforce_layers
    def refit(prepared,*args,**kwargs):
        nonlocal groups
        mesh=dict(np.load(Path(prepared)/'source.npz'))
        canonical=np.load(correspondence)['canonicalNativeFace']
        groups=physical_groups(mesh,canonical)
        return original_refit(prepared,*args,**kwargs)
    def enforce(p,t,q,initial,rotation,fixed,report,graph,*args,**kwargs):
        controls=kwargs.get('clearance_controls')
        if controls is not None and groups:
            exact=np.array(fixed,copy=True)
            skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']])
            exact[np.unique(t[skin])]=True
            kwargs['clearance_controls'],audit=close_controls(controls,exact,groups)
            if audit['releasedTemporaryLocks']:
                events.append(audit);(dest/'patch-closure.json').write_text(json.dumps(events,indent=2))
        return original(p,t,q,initial,rotation,fixed,report,graph,*args,**kwargs)
    zone_refit.refit=refit;zone_skin_clearance.enforce_layers=enforce
