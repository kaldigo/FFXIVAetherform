"""Common adaptive triangulation of paired native garment panels."""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from v4_deformation import normals
from reference_surface import areas as triangle_areas

EPS=2e-7
KEY=9

def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def area(p):
    return .5*cross(p,np.roll(p,-1,axis=0)).sum()


def tidy(p):
    p=np.asarray(p).reshape(-1,2)
    if len(p)<3:
        return np.empty((0,2))
    keep=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)>EPS
    p=p[keep]
    return p if len(p)>=3 and abs(area(p))>1e-7 else np.empty((0,2))


def half(p,a,b):
    """Clip against the left side of the line and return the rejected side."""
    d=cross(b-a,p-a)
    inside=d>=-EPS
    if inside.all():
        return p,np.empty((0,2))
    if not inside.any():
        return np.empty((0,2)),p
    keep=[]
    reject=[]
    for i in range(len(p)):
        j=(i+1)%len(p)
        (keep if inside[i] else reject).append(p[i])
        if inside[i]!=inside[j]:
            q=p[i]+np.clip(d[i]/(d[i]-d[j]),0.,1.)*(p[j]-p[i])
            keep.append(q)
            reject.append(q)
    return tidy(keep),tidy(reject)


def clip(one,two):
    p=one
    for a,b in zip(two,np.roll(two,-1,axis=0)):
        p,_=half(p,a,b)
        if not len(p):
            break
    return p


def bary(uv,p):
    ab=(uv[1:]-uv[0]).T
    bc=np.linalg.solve(ab,(np.asarray(p)-uv[0]).T).T
    return np.concatenate((1.-bc.sum(axis=-1,keepdims=True),bc),axis=-1)


def on_segment(p,a,b):
    d=b-a
    s=((p-a)@d)/(d@d)
    length=np.linalg.norm(d)
    good=(s*length>2e-6)&((1.-s)*length>2e-6)&(np.abs(cross(d,p-a))<5e-7*length)
    return p[good][np.argsort(s[good])]


def stitch(poly,points):
    pieces=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        pieces.extend((a[None],on_segment(points,a,b)))
    return tidy(np.concatenate(pieces))


def triangulate(poly):
    """Ear clipping on a convex polygon, preserving collinear border points."""
    pending=list(range(len(poly)))
    faces=[]
    while len(pending)>3:
        p=poly[pending]
        before=np.roll(p,1,axis=0)
        after=np.roll(p,-1,axis=0)
        corner=cross(p-before,after-p)
        turn=np.argsort(-corner)
        for j in turn:
            if corner[j]<=1e-8:
                raise ValueError('Degenerate overlap cell')
            ids=[pending[(j-1)%len(pending)],pending[j],pending[(j+1)%len(pending)]]
            if len(pending)==4:
                left=np.delete(p,j,axis=0)
                if area(left)<1e-8:
                    continue
            faces.append(ids)
            pending.pop(j)
            break
        else:
            raise ValueError('Untriangulable overlap cell')
    return np.asarray(faces+[pending],dtype=int)


def sheet_vertices(native):
    p=native.reshape(-1,3)
    _,first,ids=np.unique(p.round(4),axis=0,return_index=True,return_inverse=True)
    return p[first],ids.reshape(-1,3)


def pair_native(mesh, zone, group):
    """Map whole lining triangles to matching outer topology in vanilla."""
    native=mesh['sourcePosition']
    hosts=np.flatnonzero(np.isin(zone,group['host_zones']))
    lining=np.flatnonzero(np.isin(zone,group['follower_zones']))
    hp,ht=sheet_vertices(native[hosts])
    lp,lt=sheet_vertices(native[lining])
    if len(lp)*len(hp)>8_000_000:
        return {}  # Bound the assignment cost on unusually dense sources.
    distance=cdist(lp,hp)
    li,hi=linear_sum_assignment(distance)
    correspondence=np.full(len(lp),-1,dtype=int)
    correspondence[li]=hi
    host_index={tuple(sorted(row)):k for k,row in enumerate(ht)}
    tagged={}
    used=set()
    for face,l in zip(lining,lt):
        h=correspondence[l]
        ix=host_index.get(tuple(sorted(h)))
        if ix is None or ix in used or len(set(h))!=3:
            continue
        where=ht[ix]
        order=np.array([np.flatnonzero(where==v)[0] for v in h])

        # An authored continuation at the waist can have matching topology
        # despite a large separation. It belongs outside this overlap test.
        opposed=normals(native[face:face+1])[0]@normals(native[hosts[ix]:hosts[ix]+1])[0]
        if np.max(distance[l,h])<=6. and opposed<-.5:
            used.add(ix)
            tagged[int(face)]=(int(hosts[ix]),order)
    return tagged

def make_charts(mesh, matched):
    original=mesh['sourceBarycentric'][:,:,1:]*1000.
    children={i:np.flatnonzero(mesh['sourceFace']==i) for i in np.unique(mesh['sourceFace'])}
    for liner,(outer,order) in matched.items():
        ho,li=children[outer],children[liner]
        lower=mesh['sourceBarycentric'][li]
        common=np.zeros_like(lower)
        common[:,:,order]=lower
        hxy,lxy=original[ho],common[:,:,1:]*1000.
        a0,a1=hxy.min(axis=1),hxy.max(axis=1)
        b0,b1=lxy.min(axis=1),lxy.max(axis=1)
        ii,jj=np.where(np.all(a0[:,None]<=b1[None]+1e-7,axis=2)&np.all(b0[None]<=a1[:,None]+1e-7,axis=2))
        records=[]
        for i,j in zip(ii,jj):
            x,y=hxy[i],lxy[j]
            cell=clip(x if area(x)>0 else x[::-1],y if area(y)>0 else y[::-1])
            if len(cell):
                records.append((int(ho[i]),int(li[j]),cell))
        geometry={int(i):v for i,v in zip(np.r_[ho,li],np.r_[hxy,lxy])}
        yield (outer,liner,geometry,records)

def prepare_shared_topology(mesh, charts):
    """Split matched cells identically and propagate their cuts to neighboring faces."""
    surface_areas=triangle_areas
    tri=mesh['triangles']
    old_count=len(mesh['position'])
    edge_marks=defaultdict(dict)
    face_charts={}
    canonical_positions=np.full((old_count,2),-1,dtype=int)
    for face,vids in enumerate(tri):
        for k,v in enumerate(vids):
            if canonical_positions[v,0]<0:
                canonical_positions[v]=(face,k)

    def remember_edge(face,p,w):
        zeros=np.flatnonzero(abs(w)<EPS)
        if len(zeros)!=1:
            return
        edge=np.delete(tri[face],zeros[0])
        ww=np.delete(w,zeros[0])
        order=np.argsort(edge)
        key=tuple(edge[order])
        param=float(ww[order[1]])
        if EPS<param<1-EPS:
            edge_marks[key][round(param,KEY)]=param

    for ci,(h,l,coords,cells) in enumerate(charts):
        for f in coords:
            if f in face_charts:
                raise ValueError('Duplicate native pairing assigned a render face twice')
            face_charts[f]=ci
        for hf,lf,poly in cells:
            for face in (hf,lf):
                b=bary(coords[face],poly)
                for p,w in zip(poly,b):
                    remember_edge(face,p,w)

    def inject_extra(face,uv):
        pieces=[]
        for j,k in ((0,1),(1,2),(2,0)):
            a,b=tri[face,[j,k]]
            for u in edge_marks.get(tuple(sorted([a,b])),{}).values():
                if a>b:
                    u=1-u
                pieces.append((1-u)*uv[j]+u*uv[k])
        return np.asarray(pieces).reshape(-1,2)

    # The identical polygon subdivision is stored twice. Boundary points
    # introduced on either side are explicitly shared before triangulation.
    for _ in range(3):
        previous=sum(len(row) for row in edge_marks.values())
        for h,l,coords,cells in charts:
            pools={f:inject_extra(f,uv) for f,uv in coords.items()}
            for hf,lf,poly in cells:
                q=stitch(poly,np.r_[pools[hf],pools[lf]])
                if not len(q):
                    continue
                for f in (hf,lf):
                    for point,w in zip(q,bary(coords[f],q)):
                        remember_edge(f,point,w)
        if sum(len(row) for row in edge_marks.values())==previous:
            break

    parent=canonical_positions[:,0].tolist()
    source_bary=np.eye(3)[canonical_positions[:,1]].tolist()
    new_tri=[]
    new_parent=[]
    new_cell=[]
    vertex_cache={}
    host_at_lining=defaultdict(list)
    cell_topology=[]

    def vertex(f,q,w):
        w=np.asarray(w)
        zeros=np.flatnonzero(abs(w)<EPS)
        if len(zeros)>=2:
            return int(tri[f,np.argmax(w)])
        if len(zeros)==1:
            edge=np.delete(tri[f],zeros[0])
            coeff=np.delete(w,zeros[0])
            o=np.argsort(edge)
            key=(tuple(edge[o]),round(float(coeff[o[1]]),KEY))
        else:
            key=(f,*w.round(KEY))
        if key not in vertex_cache:
            vertex_cache[key]=len(parent)
            parent.append(f)
            source_bary.append(w.tolist())
        return vertex_cache[key]

    def cell_triangles(q):
        if len(q)==3:
            return q,np.array([[0,1,2]])
        try:
            return q,triangulate(q)
        except ValueError:
            n=len(q)
            ids=np.c_[np.arange(n),np.roll(np.arange(n),-1),np.full(n,n)]
            return np.r_[q,q.mean(axis=0)[None]],ids

    def add(f,ids,w,order,cell):
        for k in order:
            v=np.asarray(ids)[k]
            if len(np.unique(v))<3:
                continue
            new_tri.append(v)
            new_parent.append(f)
            new_cell.append(cell)

    for ci,(h,l,coords,cells) in enumerate(charts):
        pools={f:inject_extra(f,uv) for f,uv in coords.items()}
        for hf,lf,poly in cells:
            poly=stitch(poly,np.r_[pools[hf],pools[lf]])
            if not len(poly):
                continue
            q,paired_tri=cell_triangles(poly)
            hw,lw=bary(coords[hf],q),bary(coords[lf],q)
            hh=np.array([vertex(hf,p,w) for p,w in zip(q,hw)])
            ll=np.array([vertex(lf,p,w) for p,w in zip(q,lw)])
            cell=len(cell_topology)
            cell_topology.append((hh,ll,paired_tri))
            add(hf,hh,hw,paired_tri[:,[0,2,1]] if area(coords[hf])<0 else paired_tri,cell)
            add(lf,ll,lw,paired_tri[:,[0,2,1]] if area(coords[lf])<0 else paired_tri,cell)
            for hv,lv,wh,wl in zip(hh,ll,hw,lw):
                host_at_lining[lv].append((hv,hf,lf,wh,wl))
    identity=np.eye(3)
    regular=np.array([[0.,0.],[1000.,0.],[0.,1000.]])
    for f,t in enumerate(tri):
        if f in face_charts:
            continue
        border=inject_extra(f,regular)
        if not len(border):
            add(f,t,identity,np.array([[0,1,2]]),-1)
            continue
        poly=stitch(regular,border)
        q,rr=cell_triangles(poly)
        w=bary(regular,q)
        add(f,[vertex(f,p,bb) for p,bb in zip(q,w)],w,rr,-1)

    parent=np.asarray(parent)
    source_bary=np.asarray(source_bary)
    float_rest=np.einsum('ni,nij->nj',source_bary,mesh['position'][tri[parent]])
    float_ref=np.einsum('ni,nij->nj',source_bary,mesh['flatPosition'][tri[parent]])
    float_rest[:old_count]=mesh['position']
    float_ref[:old_count]=mesh['flatPosition']
    new_tri=np.asarray(new_tri,dtype=int)
    new_parent=np.asarray(new_parent)
    new_cell=np.asarray(new_cell)
    areas=surface_areas(float_rest[new_tri])
    good=areas>=1e-9
    new_tri,new_parent,new_cell=new_tri[good],new_parent[good],new_cell[good]
    err=np.bincount(new_parent,weights=areas[good],minlength=len(tri))-surface_areas(mesh['position'][tri])
    if np.max(abs(err))>.001:
        raise ValueError(f'Common refinement failed source area verification by {abs(err).max():.6f} mm²')
    face_native=mesh['sourceFace'][new_parent]
    old_ref=mesh['position'][tri[new_parent]]
    e=old_ref[:,1:]-old_ref[:,:1]
    rel=float_rest[new_tri]-old_ref[:,:1]
    axes=np.einsum('fij,fkj->fik',e,e)
    d=np.einsum('fij,fkj->fik',rel,e)
    bc=d@np.linalg.inv(axes)
    w=np.concatenate((1.-bc.sum(axis=2,keepdims=True),bc),axis=2)
    face_native_bary=w@mesh['sourceBarycentric'][new_parent]
    source_uv=mesh['uv'] if mesh['uv'].ndim==3 else mesh['uv'][tri]
    face_uv=w@source_uv[new_parent]
    return dict(position=float_rest,flat=float_ref,uv=face_uv,triangles=new_tri,sourceFace=face_native,
                sourceBarycentric=face_native_bary,original_faces=new_parent,matched_cell=new_cell,
                lineage_face=parent,lineage_bary=source_bary,host_at_lining=host_at_lining,
                numerical_slivers=int((~good).sum()),max_source_area_error_mm2=float(abs(err).max()),
                shared_cells=len(cell_topology),shared_triangles_per_layer=sum(len(c[2]) for c in cell_topology))



def refine(mesh, zones, groups):
    """Build a common partition only for geometrically validated native pairs."""
    if not groups:
        return mesh, {}
    labels = np.full(len(mesh['sourcePosition']), -1)
    for zone in zones['zones']:
        labels[zone['sourceFaces']] = zone['id']
    matched = {}
    for group in groups:
        candidates = pair_native(mesh, labels, group)
        for zone in group['follower_zones']:
            faces = np.flatnonzero(labels==zone)
            hits = np.isin(faces,list(candidates))
            area = triangle_areas(mesh['sourcePosition'][faces])
            if not hits.any() or area[hits].sum() < .9*area.sum():
                return mesh, dict(skipped='incomplete native overlap', native_pairs=len(candidates),
                                  follower_faces=len(faces), covered_faces=int(hits.sum()))
        matched.update(candidates)
    if not matched:
        return mesh, {}
    top = prepare_shared_topology(mesh, list(make_charts(mesh, matched)))
    owners = np.full(len(top['position']), -1, dtype=int)
    faces = owners.copy()
    for lv, entries in top['host_at_lining'].items():
        faces[lv] = entries[0][1]
        owners[lv] = entries[0][0]
    tri = top['triangles']
    src = top['sourceFace']
    child = np.isin(src, list(matched))
    host = np.isin(src, [h for h, _ in matched.values()])
    # UV duplicates have independent native IDs. Compare by geometric address.
    _, alias = np.unique(top['flat'].round(5), axis=0, return_inverse=True)
    def canonical(t):
        return sorted(map(tuple,np.sort(alias.ravel()[t],axis=1)))
    if (owners[tri[child]] < 0).any() or canonical(owners[tri[child]]) != canonical(tri[host]):
        raise ValueError('Overlay faces lost a corresponding edge')
    parent = top['original_faces']
    w = top['sourceBarycentric']
    refined = dict(mesh, triangles=tri, position=top['position'], flatPosition=top['flat'],
                   sourceFace=src, sourceBarycentric=w, uv=top['uv'], overlayOwner=owners, overlayFace=faces,
                   overlayParent=top['lineage_face'],overlayBary=top['lineage_bary'],
                   weights=w @ mesh['sourceWeights'][src], group=mesh['sourceGroups'][src])
    for key in ('normalMapTarget','normalMapTargetValid'):
        if key in mesh:
            refined[key]=mesh[key][parent]
    for key in ('controlPosition','authoredCurveBaseline','flareDelta'):
        if key in mesh:
            refined[key]=resample(mesh,top,mesh[key])
    refined['normal']=w@mesh['sourceNormal'][src]
    report=dict(native_pairs=len(matched), matched_triangles=int(child.sum()),
                added_faces=len(tri)-len(mesh['triangles']), paired_vertices=int((owners>=0).sum()),
                max_source_area_error_mm2=top['max_source_area_error_mm2'])
    return refined, report

def resample(mesh, top, vertices):
    result=np.einsum('ni,nij->nj',top['lineage_bary'],vertices[mesh['triangles'][top['lineage_face']]])
    result[:len(vertices)]=vertices
    return result



def emit(refined, mesh, position, report):
    '''Transfer solved motion through the common cells with a signed native lining gap.'''
    from v4_shared_drape import fade
    parent = refined['overlayParent']
    weights = refined['overlayBary']
    result = np.einsum('ni,nij->nj',weights,position[mesh['triangles'][parent]])
    result[:len(position)] = position
    lv = np.flatnonzero(refined['overlayOwner'] >= 0)
    hv = refined['overlayOwner'][lv]
    hf = refined['overlayFace'][lv]
    native_normal = normals(mesh['sourcePosition'])[mesh['sourceFace'][hf]]
    normal = normals(position[mesh['triangles'][hf]])
    flat = np.zeros_like(result)
    flat[refined['triangles']] = refined['sourceBarycentric'] @ refined['sourcePosition'][refined['sourceFace']]
    gap = np.einsum('ij,ij->i',flat[lv]-flat[hv],native_normal)
    coincident = np.linalg.norm(flat[lv]-flat[hv],axis=1)<.01
    handoff = report['drape']['automaticHandoff']
    top = handoff['preserve_above_source_y_mm']
    low = handoff['full_drape_below_source_y_mm']
    blend = fade((top-flat[lv,1])/(top-low))
    result[lv] += blend[:,None]*(result[hv]+normal*gap[:,None]-result[lv])
    result[lv[coincident]] = result[hv[coincident]]
    return result


def bind_trim(mesh, p, zones, rep):
    """Use original layer addresses instead of offsets from the neutral reconstruction."""
    from v4_attachments import frames
    from compare_af_bases import closest_surface
    t=mesh['triangles']
    z=face_zones(mesh,zones)
    raw=np.zeros_like(p)
    raw[t]=mesh['sourceBarycentric']@mesh['sourcePosition'][mesh['sourceFace']]
    for group in rep['driver']['draped_groups']:
        host=group['host_zones']
        both=host+group['follower_zones']
        children=[zone['id'] for zone in zones['zones'] if zone.get('carrier',{}).get('zone') in both]
        ids=np.setdiff1d(np.unique(t[np.isin(z,children)]),np.unique(t[np.isin(z,both)]))
        if not len(ids):continue
        faces=t[np.isin(z,host)]
        d,j,b=closest_surface(raw[ids],raw[faces])
        cells=faces[j]
        center=lambda pts:np.einsum('ij,ijk->ik',b,pts[cells])
        offset=frames(raw[cells])@(raw[ids]-center(raw))[:,:,None]
        target=center(p)+(frames(p[cells]).transpose(0,2,1)@offset)[:,:,0]
        weight=np.clip((12.-d)/6.,0.,1.)
        p[ids]+=weight[:,None]*(target-p[ids])
    return p


def face_zones(mesh,zones):
    labels=np.full(len(mesh['sourcePosition']),-1)
    for zone in zones['zones']:
        labels[zone['sourceFaces']]=zone['id']
    return labels[mesh['sourceFace']]


def apply(mesh, position, prefit, zones, report):
    """Generate the matching topology from source addresses and emit both sides
    from the solved driver. Leave unsupported or ambiguous overlaps on the
    original topology, including their source lineage.
    """
    groups = report.get('driver',{}).get('draped_groups',[])
    if len(groups)!=1 or not report['drape'].get('automaticHandoff'):
        return mesh, position, {}
    from v4_drape_field import carry
    protected=np.linalg.norm(position-prefit,axis=1)<1.e-8
    carried=carry(mesh,prefit,position,protected,18.,face_zones(mesh,zones),report)
    try:
        refined, stats=refine(mesh,zones,groups)
        if refined is not mesh:
            shared=emit(refined,mesh,carried,report)
            return refined,bind_trim(refined,shared,zones,report),stats
    except (ValueError,np.linalg.LinAlgError) as error:
        stats=dict(skipped=str(error))
    stats['coupled_fallback']=not np.array_equal(carried,position)
    return mesh, carried, stats
