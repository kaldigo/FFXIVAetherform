"""Move analyzed carrier attachments with the current parent surface."""
import inspect,linecache,sys
import numpy as np
from scipy.sparse import coo_matrix,vstack
from compare_af_bases import closest_surface
from zone_solve import triangle_frames
from contact_frame_jacobian import frame_gradient

def refinement_domain(mesh,zones,graph,binding):
    t=mesh['triangles'];fz=graph['faceZone'];selected={z['id'] for z in zones['zones'] if z.get('effectiveModel',z['model'])=='supported-sheet'}
    while True:
        expanded=selected|{z['id'] for z in zones['zones'] if z.get('carrier',{}).get('zone') in selected and z.get('effectiveModel',z['model'])!='skin'}
        if expanded==selected:break
        selected=expanded
    dependent={z['id'] for z in zones['zones'] if z['id'] in selected and z.get('carrier',{}).get('zone') in selected}
    allowed=np.zeros(len(mesh['position']),bool);allowed[np.unique(t[np.isin(fz,list(selected))])]=True;allowed[np.unique(t[~np.isin(fz,list(selected))])]=False
    body_roots=[v for z,v in graph['roots'].items() if int(z) not in dependent and len(v)];body_roots=np.unique(np.concatenate(body_roots)) if body_roots else np.empty(0,int)
    skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in fz]);allowed[body_roots]=False;allowed[binding['uvBackedVertex']]=False;allowed[np.unique(t[skin])]=False
    return allowed,skin,selected,dependent,body_roots

class Attachments:
    def __init__(self,mesh,zones,graph,selected,reference_position=None):
        p=mesh['position'];t=mesh['triangles'];fz=graph['faceZone'];self.records=[];self.summary=[];self.size=p.size
        reference=p if reference_position is None else reference_position
        for zone in zones['zones']:
            carrier=zone.get('carrier',{});parent=carrier.get('zone')
            if zone['id'] not in selected or parent not in selected:continue
            host_faces=np.flatnonzero(fz==parent)
            if not len(host_faces):continue
            kind=carrier.get('kind');vertices=np.unique(t[fz==zone['id']]);roots=np.asarray(graph['roots'][zone['id']],int)
            # Clearance may bend the applied surface. Only its attachment curve
            # is a positional constraint; the remaining surface is coupled softly.
            child=roots
            child=child[~np.isin(child,np.unique(t[host_faces]))]
            if not len(child):continue
            _,hit,bary=closest_surface(p[child],p[t[host_faces]]);host=t[host_faces[hit]];frames=triangle_frames(reference[host]);offset=reference[child]-np.einsum('ni,nij->nj',bary,reference[host]);coordinates=np.einsum('nji,nj->ni',frames,offset)
            self.records.append((child,host,bary,coordinates));self.summary.append(dict(zone=int(zone['id']),parentZone=int(parent),kind=kind,points=len(child),actsOn='support-curve' if kind in ['supported-detail','articulated-trim','articulated-continuation'] else 'applied-surface'))
    def rows(self,q):
        rr=[];cc=[];vv=[];bounds=[]
        for child,host,bary,coordinates in self.records:
            frames=triangle_frames(q[host]);target=np.einsum('ni,nij->nj',bary,q[host])+np.einsum('nij,nj->ni',frames,coordinates);residual=q[child]-target
            for axis in range(3):
                vector=np.broadcast_to(np.eye(3)[axis],(len(child),3));gradient=-bary[:,:,None]*vector[:,None]-frame_gradient(q[host],vector,coordinates)
                for i,vertex in enumerate(child):
                    row=len(bounds);vertices=np.r_[vertex,host[i]];g=np.r_[np.eye(3)[axis][None],gradient[i]];rr.extend([row]*12);cc.extend((3*vertices[:,None]+np.arange(3)).ravel().tolist());vv.extend(g.ravel().tolist());bounds.append(float(np.sum(g*q[vertices])-residual[i,axis]))
        return coo_matrix((vv,(rr,cc)),shape=(len(bounds),self.size)).tocsr(),np.asarray(bounds)

def install(factory):
    import zone_layers
    original_rows=zone_layers.layer_rows;cached_position=None;cached=None
    def rows(*args,**kwargs):
        nonlocal cached_position,cached
        data=original_rows(*args,**kwargs);q=args[2]
        if cached_position is None or not np.array_equal(cached_position,q):cached=factory.rows(q);cached_position=q.copy()
        A,target=cached
        if not len(target):return data
        extra=vstack([A,-A],format='csr');bound=np.r_[target-.002,-target-.002];kinds=['carried-attachment']*len(bound)
        if data is None:return extra,bound,kinds
        result=(vstack([data[0],extra],format='csr'),np.r_[data[1],bound],data[2]+kinds)
        if len(data)>3:result+=(np.r_[data[3],np.full((len(bound),2),-1,int)],)
        return result
    changed=[]
    for module in list(sys.modules.values()):
        for name,value in list(vars(module).items()):
            if value is original_rows:setattr(module,name,rows);changed.append((module,name))
    original=zone_layers.enforce_layers;code=inspect.getsource(original);marker="(np.array(kinds)!='triangle-layer-separation')";assert code.count(marker)==2
    code=code.replace(marker,"~np.isin(kinds,['triangle-layer-separation','carried-attachment'])")
    for marker in ['compatible=(~used)&(current>tolerance)&(current<bound)','compatible=(authority<1e-10)&(current>tolerance)&(current<bound)']:
        assert code.count(marker)==1;code=code.replace(marker,marker+"&~np.isin(kinds,['carried-attachment'])")
    name='<parent-relative garment attachments>';linecache.cache[name]=(len(code),None,code.splitlines(True),name);exec(compile(code,name,'exec'),zone_layers.__dict__);original.__code__=zone_layers.enforce_layers.__code__;zone_layers.enforce_layers=original
    def restore():
        for module,name in changed:
            if getattr(module,name,None) is rows:setattr(module,name,original_rows)
    return restore
