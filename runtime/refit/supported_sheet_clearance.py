"""Experimental analysis-driven smooth clearance for drapes and their carriers."""
import inspect,linecache
import numpy as np
from scipy.sparse import diags

def install(mesh,report,graph):
    import zone_layers,zone_skin_clearance
    triangles=mesh['triangles'];face_zone=graph['faceZone']
    length=np.zeros(len(mesh['position']));panels=[]
    for zone in report['zones']:
        if zone.get('effectiveModel',zone['model'])!='supported-sheet':continue
        ids=np.unique(triangles[face_zone==zone['id']])
        if not len(ids):continue
        extent=np.sort(np.ptp(mesh['nativeFlatPosition'][ids],axis=0))
        # A small supported ornament must not inherit a smoothing length larger
        # than the ornament itself. Retain the same source-relative scale for
        # every sheet, including narrow details carried by articulated gear.
        span=float(extent[-2]);scale=float(min(.2*span,80.))
        length[ids]=np.maximum(length[ids],scale)
        panels.append(dict(zone=int(zone['id']),dependent=zone['model']=='carrier-relative',sourceSpanMm=span,bendingLengthMm=scale))
    zone_layers.supported_sheet_bending_length=length
    original=zone_layers.enforce_layers;code=inspect.getsource(original)
    marker='    energy=diags(np.maximum(mass,1e-6))+18.**2*K'
    assert code.count(marker)==1
    code=code.replace(marker,marker+'\n    energy+=18.**2*(K@diags(supported_sheet_bending_length**2/np.maximum(mass,1e-6))@K)')
    name='<analysis driven supported-sheet clearance>'
    linecache.cache[name]=(len(code),None,code.splitlines(True),name)
    exec(compile(code,name,'exec'),zone_layers.__dict__)
    original.__code__=zone_layers.enforce_layers.__code__;zone_layers.enforce_layers=original
    previous=zone_skin_clearance.enforce_layers
    def enforce(p,t,q,initial,rotation,fixed,zones,graph,*args,**kwargs):
        value=kwargs.get('repair_vertices');repair=np.asarray([] if value is None else value,int)
        affected=np.unique(graph['faceZone'][np.isin(t,repair).any(1)])
        selected=[int(z) for z in affected if zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='supported-sheet']
        released=np.unique(t[np.isin(graph['faceZone'],selected)])
        controls=np.asarray(kwargs['clearance_controls'],bool).copy();controls[released]=False;controls[fixed]=True
        skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']]);controls[np.unique(t[skin])]=True
        kwargs['clearance_controls']=controls;kwargs['repair_vertices']=np.union1d(repair,released)
        return previous(p,t,q,initial,rotation,fixed,zones,graph,*args,**kwargs)
    zone_skin_clearance.enforce_layers=enforce
    return dict(panels=panels,skinAndUvControlsRetained=True,garmentSpecificMasks=False)
