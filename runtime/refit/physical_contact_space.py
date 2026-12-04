"""A released physical point needs the same correction space on every copy."""
import json
from pathlib import Path
import numpy as np
from physical_contact_patch import close_controls

def close_repair_vertices(repair,exact,groups):
    marked=np.zeros(len(exact),bool);marked[np.asarray(repair,dtype=int)]=True
    before=int(marked.sum());changed=0
    for group in groups:
        if exact[group].any() or not marked[group].any() or marked[group].all():continue
        marked[group]=True;changed+=1
    return np.flatnonzero(marked),dict(addedTangentReleaseVertices=int(marked.sum())-before,expandedTangentGroups=changed)

def install(correspondence,output):
    import zone_skin_clearance,zone_refit
    from dense_physical_sheet_points import groups as physical_groups
    dest=Path(output);dest.mkdir(parents=True,exist_ok=True);groups=[];events=[]
    original_refit=zone_refit.refit;original=zone_skin_clearance.enforce_layers
    def refit(prepared,*args,**kwargs):
        nonlocal groups
        mesh=dict(np.load(Path(prepared)/'source.npz'));canonical=np.load(correspondence)['canonicalNativeFace'];groups=physical_groups(mesh,canonical)
        return original_refit(prepared,*args,**kwargs)
    def enforce(p,t,q,initial,rotation,fixed,report,graph,*args,**kwargs):
        controls=kwargs.get('clearance_controls')
        if controls is not None and groups:
            exact=np.array(fixed,copy=True);skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']]);exact[np.unique(t[skin])]=True
            kwargs['clearance_controls'],audit=close_controls(controls,exact,groups)
            if kwargs.get('repair_vertices') is not None:
                kwargs['repair_vertices'],space=close_repair_vertices(kwargs['repair_vertices'],exact,groups);audit.update(space)
            if audit['releasedTemporaryLocks'] or audit.get('addedTangentReleaseVertices',0):
                events.append(audit);(dest/'patch-and-space-closure.json').write_text(json.dumps(events,indent=2))
        return original(p,t,q,initial,rotation,fixed,report,graph,*args,**kwargs)
    zone_refit.refit=refit;zone_skin_clearance.enforce_layers=enforce
