"""Native skin, movement and writer adapter for the V4 shape worker."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial import cKDTree
from shape_fit import read,load_snapshot,closest_surface
from v4_simplification import simplify_export
from v4_movement_export import apply_movement
from v4_skin_export import replace_skin,registered
from uv_fitting_skin import cut_fitting_skin
from zone_surfaces import read_source
from garment_zones import analyze,read_body_map
from context_shape import request

def write(path,obj):
    path.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))

def registered_before_bake(mid):
    paths=request.get('registration')
    if not paths:return False
    from reference_surface import field
    def surfaces(path,mesh_id=None):
        _,raw,meshes=load_snapshot(path)
        for m in meshes:
            if 'b0001' not in m['material'] or (mesh_id is not None and m['id']!=mesh_id):continue
            t=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
            yield field(raw,m,0)[t,:3]*1000,field(raw,m,4)[t,:2]
    stock=[dict(position=p,uv=u,skin=True) for xyz,uv in surfaces(paths[1]) for p,u in zip(xyz,uv)]
    return bool(stock) and any(registered(pos,uv,stock) for pos,uv in surfaces(paths[0],mid))

def male_skin(draw,slot,body,fit,atlas,high,low,refs):
    mid=draw['mesh']
    source=np.flatnonzero(high['sourceMesh']==mid)
    pos,uv=high['sourcePosition'][source],high['sourceUv'][source]
    if not registered(pos,uv,refs) and not registered_before_bake(mid):raise ValueError('Unregistered male skin')
    # Carry the render vertices back through the independent fitting mesh
    # to the neutral atlas. Native skin support is tested in vanilla space.
    faces=body['triangles']
    group=body['group']
    use=np.flatnonzero(group==('top' if slot=='_top' else 'legs'))
    tri=faces[use]
    p=body['positions']
    ids,inv=np.unique(tri.ravel(),return_inverse=True)
    _,f,b=closest_surface(p[ids],fit['positions'][fit['triangles']])
    mapped=np.einsum('ij,ijk->ik',b,atlas['mappedPosition'][fit['triangles'][f]])
    neutral=mapped[inv].reshape(-1,3,3)
    # Register visible geometry and use its actual UV islands for the cut.
    chart=body['uv'][tri]
    prior=low['position'][low['triangles'][low['sourcePart']==mid]]
    cloth=low['position'][low['triangles'][low['sourcePart']!=mid]]
    distance=closest_surface(neutral.mean(1),pos)[0]
    evidence=closest_surface(p[tri].mean(1),prior)[0]
    keep=(distance<3.)|(evidence<4.)
    if not np.any(keep):raise ValueError('No corresponding native skin')
    n=body['normals'][tri]
    if len(cloth):
        cut=cut_fitting_skin(chart[keep],chart,p[tri],n,chart,cloth,prior=prior)
        parent,bc=cut['parent'],cut['bary']
        points,normals,tex=(cut[k] for k in ('position','normal','uv'))
    else:
        parent=np.flatnonzero(keep)
        bc=np.broadcast_to(np.eye(3),(len(parent),3,3))
        points,normals,tex=p[tri[parent]],n[parent],chart[parent]
    if not len(parent) or (np.linalg.det(bc)<=0).any():raise ValueError('Bad skin cut')
    # Match source masks in 3D so opposite UV islands remain distinct.
    anchors=bc@neutral[parent]
    _,owner,_=closest_surface(anchors.mean(1),pos)
    sub=high['sourceSubmesh'][source]
    if set(sub[owner])!=set(sub):raise ValueError('Source skin mask lost')
    q,inv=np.unique(anchors.reshape(-1,3),axis=0,return_inverse=True)
    _,nf,nb=closest_surface(q,pos)
    nf=nf[inv].reshape(-1,3)
    nb=nb[inv].reshape(-1,3,3)
    normals=normals/np.maximum(1e-12,np.linalg.norm(normals,axis=2,keepdims=True))
    # Preserve shared boundary positions exactly at full native vertices.
    waist=body['torsoRing']
    d,j=cKDTree(p[waist]).query(points)
    pinned=(d<.002)&(bc.max(2)>1-1e-9)
    points[pinned]=p[waist[j[pinned]]]
    normals[pinned]=body['normals'][waist[j[pinned]]]
    _,groups=np.unique(points.reshape(-1,3).round(6),axis=0,return_inverse=True)
    groups=groups.reshape(-1,3)+len(low['position'])
    off=0 if slot=='_top' else int((group=='top').sum())
    rows=[]
    for i in range(len(parent)):
        corners=[]
        for j in range(3):
            src=int(nf[i,j]);bary=nb[i,j]
            a=(bary@pos[src]).tolist()
            corners.append(dict(group=int(groups[i,j]),nativeFace=src,bary=bary.tolist(),
               positionMm=points[i,j].tolist(),sourcePositionMm=a,sourceBodyAnchorMm=a,
               normal=normals[i,j].tolist(),uv=tex[i,j].tolist(),afFace=int(parent[i])+off,
               afBary=bc[i,j].tolist(),fittingSkin=True))
        rows.append(dict(id=i,submesh=int(sub[owner[i]]),shaped=bool((high['sourceShapeFace'][source[nf[i]]]>=0).any()),corners=corners))
    draw['faces']=rows
    return dict(replaced=True,triangles=len(rows),supportFaces=int(keep.sum()),waistCorners=int(pinned.sum()))

def soften_close_front(low, rest, skin_parts):
    # Smooth the change in forward depth on continuous cloth, leaving source details intact.
    t, x = low['triangles'], low['position']
    cloth = ~np.isin(low['sourcePart'], list(skin_parts))
    ids = np.unique(t[cloth])
    xyz = x[ids]
    mask = (np.abs(xyz[:,0]) < 135) & (xyz[:,2] > 40) & (xyz[:,1] > 1060) & (xyz[:,1] < 1280)
    ids = ids[mask]
    if not len(ids):
        return
    source = np.zeros_like(x)
    source[t[cloth]] = rest[cloth]
    s = source[ids]
    # Estimate the underbust span in vertical sections. Preserve authored
    # depressions by removing the corresponding envelope on the source.
    def fade(v):
        v = np.clip(v,0.,1.)
        return v*v*(3.-2.*v)
    u,h,z = x[ids].T
    gate = fade((h-1090)/55)*fade((1240-h)/30)*fade((125-abs(u))/35)*fade((z-48)/25)
    # Bound temporary memory even on highly subdivided body pieces.
    if len(ids) > 6000:
        return
    tree = cKDTree(s / [8., 36., 30.])
    pairs = tree.sparse_distance_matrix(tree, 2.8, output_type='coo_matrix')
    i,j = pairs.row,pairs.col
    def envelope(points, slope):
        du,dy,dz = (points[j]-points[i]).T
        reach = np.zeros(len(ids))
        np.maximum.at(reach,i,np.where(dy>0,dz-slope*dy-.0015*dy**2-.045*du**2,0.))
        return reach
    extra = np.maximum(0.,envelope(x[ids],.34)-envelope(s,.34))
    if extra.max() < 3.:
        return
    desired = z + extra
    w = np.exp(-.5*(((h[i]-h[j])/9)**2+((u[i]-u[j])/6)**2))
    mean = np.bincount(i,w*desired[j])/np.bincount(i,w)
    push = gate*np.clip(mean-z,0.,30.)
    # A large lift below a steep chest can introduce a second shelf.
    # Average the excess travel itself so bust depth cannot leak down
    # into the abdomen. Keep the original treatment for small lifts.
    # Broad support is needed on strongly projected shapes. Limit the change
    # to local peaks and fade back as the upper decile needs more support.
    local = fade((push.max()-10.)/6.)*fade((16.-np.percentile(push,90))/6.)
    if local > 0.:
        excess = gate*np.maximum(0.,envelope(x[ids],.55)-envelope(s,.55))
        w = np.exp(-.5*(((h[i]-h[j])/15)**2+((u[i]-u[j])/6)**2))
        support = gate*np.bincount(i,w*excess[j])/np.bincount(i,w)
        push += local*(np.minimum(support,30.)-push)
    # Restore vertical spacing where the original span folded under the chest.
    dy = h-s[:,1]
    along = np.exp(-.5*(((s[i,1]-s[j,1])/18)**2+((s[i,0]-s[j,0])/9)**2))
    adjust = np.bincount(i,along*dy[j])/np.bincount(i,along)-dy
    before = x[ids].copy()
    x[ids,1] += gate*fade((h-1120)/35)*fade((1210-h)/15)*adjust
    x[ids,2] += push
    from mesh_crossings import self_crossings
    from v4_ring_contact import strict_crossing
    faces = t[cloth]
    active = np.isin(faces, ids).any(1)
    def conflicts():
        return set(map(tuple, self_crossings(x[faces], faces, 1.e-8,
                        moving=active, test=strict_crossing)))
    changed = conflicts()
    if changed:
        proposed = x[ids].copy()
        x[ids] = before
        original = conflicts()
        if not changed - original:
            x[ids] = proposed
        else:
            print('Rejected front span with new layer contacts',len(changed-original),flush=True)

def export(shape,job,output,movement=None):
    start=time.perf_counter()
    output.mkdir(parents=True,exist_ok=False)
    case=job/'case'
    key=json.loads((shape/'report.json').read_text())['layout']
    snapshot=Path(request['snapshot'])
    s,raw,meshes=load_snapshot(snapshot)
    slot=Path(s['sourcePath']).stem[-4:]
    body,fit,ref,atlas=(read(shape/(name+'.npz')) for name in ('body','fitting','fitting-body','atlas'))
    groups=body.get('group',ref['group'])
    targets=request['targets']
    originals=request['originals']
    native_path=Path(request['nativeBodies'])
    native=json.loads(native_path.read_text())
    refs=native['ringReference']
    features=json.loads((case/'features.json').read_text())
    low=read(case/'native.npz')
    high=read(case/'v4-working/reconstruction/normal-map-reference.npz')
    # Native addresses refer to the selected visible chart, never male fit indices.
    t=low['triangles'];x=low['position'];before_span=x
    # Derive the native per-vertex morph using the reconstructed lineage.
    rest=np.einsum('nij,njk->nik',low['cornerNativeBarycentric'],high['sourcePosition'][low['cornerNativeFace'][:,0]])
    # Never apply the late local push on top of the shared contact correction.
    report = case/'v4-candidate.json'
    if (key=='female' and slot=='_top' and
            not (report.exists() and json.loads(report.read_bytes()).get('fit', {}).get('wide_front'))):
        low['position']=x.copy()
        soften_close_front(low,rest,[m['id'] for m in meshes if 'b0001' in m['material']])
        x=low['position']
    rows=[];native_positions={};held={}
    data=dict(source=s['sourcePath'],sourceSha256=s['sha256'],chestOption=key,legOption=key,legOptions=[],
        originals=originals,targets=targets,nativeBodies=str(native_path),nativePositions=native_positions,
        heldNative=held,meshes=rows,output=str(output/'fit.mdl'),report=str(output/'native-report.json'))
    order=np.r_[np.flatnonzero(groups=='top'),np.flatnonzero(groups=='legs')]
    vis=body['positions'][body['triangles'][order]]
    skin_parts=set()
    glove_parts=set()
    native_skin=set()
    waist={int(k):v for k,v in json.loads((case/'waist.json').read_text()).items()} if (case/'waist.json').exists() else {}
    for mesh in meshes:
        mid=mesh['id']
        src=np.flatnonzero(high['sourceMesh']==mid)
        if not len(src):continue
        ids=np.flatnonzero(low['sourcePart']==mid)
        is_skin=features['materialRoles'][str(int(low['material'][ids[0]]))]['role']=='skin'
        # Glove and boot skin are authored fragments outside the torso/leg atlas.
        # Retain its native material, UV and bone binding.
        if slot in ('_glv','_sho') and is_skin:native_skin.add(mid)
        if slot=='_glv' and is_skin:glove_parts.add(mid)
        if slot in ('_glv','_sho'):is_skin=False
        if is_skin and key=='female' and slot in ('_dwn','_top'):
            # A custom skin has no reliable vanilla chart for UV cutting.
            # Use the fitted native draw, preserving its original material.
            is_skin=registered(high['sourcePosition'][src],high['sourceUv'][src],refs)
        draw=dict(mesh=mid,skin=is_skin,faces=[])
        rows.append(draw)
        native_tri=np.frombuffer(raw,'<u2',mesh['indexCount'],mesh['indexOffset']).reshape(-1,3)
        parent=low['cornerNativeFace'][ids]-src[0]
        weights=low['cornerNativeBarycentric'][ids]
        face_idx,k,j=np.where(weights>=1-1e-9)
        vertex=native_tri[parent[face_idx,k],j]
        accum=np.zeros((mesh['vertexCount'],3));mass=np.zeros(len(accum))
        np.add.at(accum,vertex,x[t[ids[face_idx],k]])
        np.add.at(mass,vertex,1)
        # Collapsed native primitives can carry shape indices on a UV
        # duplicate absent from the working triangles. Use only an exact
        # same-draw positional match, leaving shape-only vertices alone.
        missing = np.unique(native_tri[mass[native_tri] == 0])
        if len(missing):
            points = high['sourcePosition'][src].reshape(-1,3)
            wanted = set(missing.tolist())
            keys = {v:tuple(p) for v,p in zip(native_tri.ravel(),points) if v in wanted}
            matches = {p:set() for p in keys.values()}
            for vertex,p in zip(native_tri.ravel(),points):
                if mass[vertex] and tuple(p) in matches:
                    matches[tuple(p)].add(vertex)
            for vertex,p in keys.items():
                copies = sorted(matches[p])
                if copies:
                    fitted = accum[copies]/mass[copies,None]
                    if np.max(np.linalg.norm(fitted-fitted[0],axis=1)) < .001:
                        accum[vertex] = fitted[0]
                        mass[vertex] = 1
        native_positions[mid]=[list(v/w) if w else None for v,w in zip(accum,mass)]
        held[mid]=[]
        if is_skin:
            skin_parts.add(mid)
            continue
        unique,inv=np.unique(t[ids].ravel(),return_inverse=True)
        _,f,b=closest_surface(x[unique],vis)
        inv=inv.reshape(-1,3)
        for a,i in enumerate(ids):
            corners=[]
            for k,v in enumerate(t[i]):
                q=inv[a,k]
                corners.append(dict(group=int(v),nativeFace=int(parent[a,k]),bary=weights[a,k].tolist(),
                   positionMm=x[v].tolist(),sourcePositionMm=rest[i,k].tolist(),sourceBodyAnchorMm=rest[i,k].tolist(),
                   normal=low['normal'][i,k].tolist(),uv=low['uv'][i,k].tolist(),afFace=int(f[q]),afBary=b[q].tolist()))
                if int(v) in waist:
                    face,corner,_=waist[int(v)]
                    corners[-1].update(waistPin=True,afFace=face,afBary=np.eye(3)[corner].tolist())
            draw['faces'].append(dict(id=int(i),submesh=int(low['nativeSubmesh'][i]),
                                      shaped=bool(low['nativeShapeDomain'][i]>=0),corners=corners))
    info={}
    if skin_parts:
        if len(skin_parts)!=1:raise ValueError('Multiple independent skin parts')
        draw=next(d for d in rows if d['skin'])
        if key=='female':
            cfg=dict(bodyAtlas=str(native_path.with_name('atlas.npz')),skinUvConvention='ffxiv-mirrored-skin')
            cfg['removable'] = [i for i,row in enumerate(s['tables']['SubMeshes']) if row['AttributeMask']]
            info['skin']=replace_skin(data,cfg,slot,high,low,atlas,ref)
        else:
            info['skin']=male_skin(draw,slot,body,fit,atlas,high,low,refs)
        if not info['skin']['replaced']:raise ValueError(info['skin'])
        if slot=='_top':
            from arm_boundaries import split_arms,canonical_positions
            split_arms(draw,s,request['body'],order,key)
            canonical_positions(draw,request,key)
            info['skin']['triangles']=len(draw['faces'])
        if slot=='_dwn':
            from leg_boundaries import replacement
            replacement(draw,s,request['body'],order,key)
            if key=='female':
                from arm_boundaries import canonical_positions
                canonical_positions(draw,request,key,legs=True)
            info['skin']['triangles']=len(draw['faces'])
        # The worker can add vertices after reconstruction. Allocate skin
        # groups beyond the final garment range, including overlay splits.
        base=len(x)
        skin_ids={}
        for face in draw['faces']:
            for corner in face['corners']:
                corner['group']=skin_ids.setdefault(corner['group'],base+len(skin_ids))
        if any(c['group']>=base for row in rows if not row['skin']
               for f in row['faces'] for c in f['corners']):
            raise ValueError('Overlapping cloth and skin group ranges')
    info['simplification']=simplify_export(data,low,skin_parts,waist)
    if movement is None:
        analysis,geometry=analyze(read_source(snapshot),read_body_map(job/'stock.gz'),infer_body_carriers=False)
        movement=dict(analysis=analysis,geometry=geometry)
    info['movement']=apply_movement(data,s,driver_path=output/'skirt_drivers.npz',**movement)
    if slot=='_top' and key=='female':
        from chest_motion import follow_chest
        info['movement']['chestGroups']=follow_chest(data,body)
    if skin_parts and info['skin']['replaced']:
        from v4_export_contact import final_clearance
        info['skinContact'] = final_clearance(rows, high, native, slot)
    from v4_export_layers import final_layers, sync_driver
    # The writer keeps native hand/foot UVs. The layer solver must still
    # treat those triangles as skin obstacles, never adjustable fabric.
    layers = [dict(d, skin=True) if d['mesh'] in native_skin else d for d in rows]
    info['layers'] = final_layers(layers, high, data.get('movement', {}), output)
    if info['layers'].get('maximumMm') or info.get('skinContact', {}).get('maxMoveMm'):
        sync_driver(output/'skirt_drivers.npz', rows)
    # Restore render-body normals at the final cut addresses. Preserve
    # garment shading splits while following the last clearance adjustment.
    from normal_transfer import update_skin, update_cloth
    for draw in rows:
        if not draw['skin']:
            update_cloth(draw,before_span)
        elif key=='female':
            update_skin(draw,ref)
    if glove_parts:
        from arm_boundaries import gloves
        info['armJoins']=gloves(data,glove_parts,request,key)
    if slot=='_sho' and key=='female' and native_skin:
        from arm_boundaries import gloves
        info['legJoins']=gloves(data,native_skin,request,key,legs=True)
    path=output/'payload.json'
    write(path,data)
    print(info,flush=True)
    info['exportSeconds']=time.perf_counter()-start
    write(output/'export.json',info)
    return info
