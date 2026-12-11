"""Analysis-linked clearance stiffness, with the existing shell-pair weight."""
import inspect,linecache
import numpy as np
from scipy.sparse import coo_matrix
from compare_af_bases import closest_surface

def uses_carrier_coupling(zone):
    carrier=zone.get('carrier',{})
    return zone.get('effectiveModel',zone['model'])=='supported-sheet' and bool(carrier.get('retainFreeSurfaceOffsets') or carrier.get('kind')=='applied-carrier')

def install(mesh,zones,graph,mutable):
    import zone_layers
    p=mesh.get('nativeFlatPosition',mesh['position']);t=mesh['triangles'];fz=graph['faceZone'];rr=[];cc=[];vv=[];children=[];parents=[];barycentrics=[];records=[]
    for zone in zones['zones']:
        carrier=zone.get('carrier',{})
        if not uses_carrier_coupling(zone):continue
        host_faces=np.flatnonzero(fz==int(carrier['zone']));vertices=np.unique(t[fz==zone['id']]);vertices=vertices[mutable[vertices]&~np.isin(vertices,np.unique(t[host_faces]))]
        if not len(vertices) or not len(host_faces):continue
        _,hit,bary=closest_surface(p[vertices],p[t[host_faces]])
        for child,face,weight in zip(vertices,host_faces[hit],bary):
            row=len(children);rr.extend([row]*4);cc.extend(np.r_[child,t[face]].tolist());vv.extend(np.r_[1.,-weight].tolist());children.append(int(child));parents.append(t[face]);barycentrics.append(weight)
        records.append(dict(zone=int(zone['id']),hostZone=int(carrier['zone']),mutableLinkedVertices=len(vertices)))
    E=coo_matrix((vv,(rr,cc)),shape=(len(children),len(p))).tocsr()
    zone_layers.carrier_clearance_operator=E;zone_layers.carrier_clearance_children=np.asarray(children,int);zone_layers.carrier_clearance_parents=np.asarray(parents,int);zone_layers.carrier_clearance_bary=np.asarray(barycentrics)
    original=zone_layers.enforce_layers;code=inspect.getsource(original);marker='    Q=(B.T@kron(energy,eye(3),format=\'csc\')@B).tocsc()';assert code.count(marker)==1
    extra="""    if len(carrier_clearance_children):
        carrier_mass=np.minimum(mass[carrier_clearance_children],np.sum(mass[carrier_clearance_parents]*carrier_clearance_bary,axis=1))
        energy+=carrier_clearance_operator.T@diags(20*carrier_mass)@carrier_clearance_operator
"""
    code=code.replace(marker,extra+marker);name='<analysis-linked carrier clearance stiffness>';linecache.cache[name]=(len(code),None,code.splitlines(True),name);exec(compile(code,name,'exec'),zone_layers.__dict__);original.__code__=zone_layers.enforce_layers.__code__;zone_layers.enforce_layers=original
    return dict(links=records,linkedMutableVertices=len(children),weight='Existing shell-pair stiffness: 20 times shared mass',hardAttachmentsChanged=False)
