"""Use the installed V4 engine in this per-garment process."""
import json,struct,hashlib,gzip
from pathlib import Path
import numpy as np
from context_shape import request, ENGINE
import runtime_v4
from reference_surface import field,load_snapshot
from uv_clearance import CoverageSurface
from shape_prototype import read,vanilla
from compare_af_bases import closest_surface

def include_extremities(shape, slot, atlas, bounds):
    """Continue clearance through the shaped wrist and ankle boundaries."""
    if 'contactExtras' in atlas:
        return
    part = {'_dwn':'feet','_sho':'feet','_top':'hands','_glv':'hands'}.get(slot)
    if not part:
        return
    path = shape / (part+'.npz')
    if not path.is_file():
        return
    with np.load(path) as model:
        faces = model['positions'][model['triangles']]
    lo, hi = bounds
    keep = ((faces.max(1) >= lo-35.) & (faces.min(1) <= hi+35.)).all(1)
    slot = '_sho' if part == 'feet' else '_glv'
    if keep.any() and slot in request['stock']:
        info,raw,meshes=load_snapshot(Path(request['stock'][slot]))
        stock=[]
        for m in meshes:
            if 'b0001' in m['material']:
                idx=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
                stock.append(field(raw,m,0)[idx,:3]*1000)
        if not stock:
            return
        atlas['sourceContactExtras']=np.concatenate(stock)
        atlas['contactExtras'] = faces[keep]
        atlas.pop('contactBody',None)


def prepare(shape,job,source):
    key=json.loads((shape/'report.json').read_text())['layout']
    stock,uv,mask,slots=vanilla(key)
    snapshot=Path(request['snapshot'])
    s,raw,meshes=load_snapshot(snapshot)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=s['sha256']:raise ValueError('Source changed')
    skin=[];charts=[]
    for m in meshes:
        if 'b0001' not in m['material']:continue
        t=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
        skin.append(field(raw,m,0)[t,:3]*1000)
        charts.append(field(raw,m,4)[t,:2])
    points = np.vstack([field(raw,m,0)[:,:3] for m in meshes])*1000
    bounds = points.min(0), points.max(0)
    def guides(cfg,atlas):
        include_extremities(shape,cfg['slot'],atlas,bounds)
        atlas['vanilla']=CoverageSurface(np.concatenate([stock[mask],atlas.get('sourceContactExtras',np.empty((0,3,3)))]),uv[mask],
            np.concatenate(skin) if skin else np.empty((0,3,3)),
            np.concatenate(charts) if charts else np.empty((0,3,2)),
            full_reference=stock,enclosure=atlas['mappedPosition'][atlas['bodyTriangles']])
        if key=='female' and cfg['slot']=='_top':
            atlas['wide_front'] = True
            import garment_rings
            materials=json.loads((Path(cfg['assets'])/'materials.json').read_text())
            ref=v4_adaptive_source.native_reference(Path(cfg['snapshot']),materials)
            cloth=ref['sourcePosition'][np.array(['b0001' not in materials[int(m)]['path'] for m in ref['sourceMaterial']],dtype=bool)]
            if len(cloth):
                return garment_rings.make(shape,cloth)
        return read(shape/'rings.npz')
    import waist_interface, v4_ring_fit, v4_adaptive_source
    from shape_guide import pelvis,waist_for
    waist=waist_for(key,shape,stock,slots,source.stem[-4:])
    waist_interface.load_waist=lambda config:waist
    if key!='female':
        v4_ring_fit.body_guide=pelvis
        v4_adaptive_source.body_guide=pelvis
    else:
        # One worker process per job. The anchored ring field supplies the
        # whole guide. A second outward projection reintroduces abdominal detail.
        import hip_join
        v4_ring_fit.body_guide=v4_adaptive_source.body_guide=lambda rest,guide,*args:guide
        runtime_v4.fit_with_drape=hip_join.wrap(runtime_v4.fit_with_drape,source.stem[-4:])
    runtime_v4.prepare_rings=guides
    with gzip.open(job/'stock.gz','wb') as f:
        f.write(b'AFW2'+struct.pack('<4i',stock.size//3,len(stock),0,0))
        f.write(stock.astype('<f8').tobytes())
        f.write(np.arange(stock.size//3,dtype='<i4').tobytes())
    return dict(layout=key,shape=str(shape),snapshot=str(snapshot),assets=str(snapshot.parent/'materials'),
        bodyAtlas=str(shape/'atlas.npz'),finalDensityReference=str(shape/'fitting-body.npz'),
        # Analyze the unmodified female source on the original continuous reference.
        # The game starter garments obscure support and attachment relationships.
        # Keep stock geometry for ring construction and clearance.
        zoneBodyReference=str(ENGINE/'data/zone-body.map.gz' if key=='female' else job/'stock.gz'),slot=source.stem[-4:])

def stage(cfg,case,source,zones,high,rest,mesh,features):
    from garment_shading import corner_normals
    from native_lineage import preserve_mesh
    h=dict(high,position=rest,**{k:mesh[k] for k in ['triangles','sourceFace','sourceBarycentric','uv']})
    h['weights']=h['sourceBarycentric']@h['sourceWeights'][h['sourceFace']]
    h['group']=h['sourceGroups'][h['sourceFace']]
    authored=np.array([features['materialRoles'][str(int(i))]['role']!='skin' for i in h['sourceMaterial'][h['sourceFace']]])
    out={**h,**mesh,'normal':corner_normals(h,mesh['position'],authored)}
    low=preserve_mesh(h,out)
    np.savez(case/'native.npz',**low)
    (case/'features.json').write_text(json.dumps(features))
    (case/'waist.json').write_text(json.dumps(cfg.get('waistAddresses',{})))
    return dict(authored=int(authored.sum()),skin=int((~authored).sum()))
