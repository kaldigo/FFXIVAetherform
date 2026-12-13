"""Use the installed V4 engine in this per-garment process."""
import json,struct,hashlib,gzip
from pathlib import Path
import numpy as np
from context_shape import request
import runtime_v4
from reference_surface import field,load_snapshot
from uv_clearance import CoverageSurface
from shape_prototype import read,vanilla
from compare_af_bases import closest_surface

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
    def guides(cfg,atlas):
        atlas['vanilla']=CoverageSurface(stock[mask],uv[mask],
            np.concatenate(skin) if skin else np.empty((0,3,3)),
            np.concatenate(charts) if charts else np.empty((0,3,2)),
            full_reference=stock,enclosure=atlas['mappedPosition'][atlas['bodyTriangles']])
        return read(shape/'rings.npz')
    import waist_interface, v4_ring_fit, v4_adaptive_source
    from shape_guide import pelvis,waist_for
    waist=waist_for(key,shape,stock,slots,source.stem[-4:])
    waist_interface.load_waist=lambda config:waist
    if key!='female':
        v4_ring_fit.body_guide=pelvis
        v4_adaptive_source.body_guide=pelvis
    runtime_v4.prepare_rings=guides
    with gzip.open(job/'stock.gz','wb') as f:
        f.write(b'AFW2'+struct.pack('<4i',stock.size//3,len(stock),0,0))
        f.write(stock.astype('<f8').tobytes())
        f.write(np.arange(stock.size//3,dtype='<i4').tobytes())
    return dict(layout=key,shape=str(shape),snapshot=str(snapshot),assets=str(snapshot.parent/'materials'),
        bodyAtlas=str(shape/'atlas.npz'),finalDensityReference=str(shape/'fitting-body.npz'),
        zoneBodyReference=str(job/'stock.gz'),slot=source.stem[-4:])

def stage(cfg,case,source,zones,high,rest,mesh,features):
    from garment_shading import corner_normals
    from native_lineage import preserve_mesh
    h=dict(high,position=rest,**{k:mesh[k] for k in ['triangles','sourceFace','sourceBarycentric','uv']})
    h['weights']=h['sourceBarycentric']@h['sourceWeights'][h['sourceFace']]
    h['group']=h['sourceGroups'][h['sourceFace']]
    authored=np.array([features['materialRoles'][str(int(i))]['role']!='skin' for i in h['sourceMaterial'][h['sourceFace']]])
    out={**h,**mesh,'normal':corner_normals(h,mesh['position'],authored)}
    low=preserve_mesh(h,out)
    np.savez_compressed(case/'native.npz',**low)
    (case/'features.json').write_text(json.dumps(features))
    (case/'waist.json').write_text(json.dumps(cfg.get('waistAddresses',{})))
    return dict(authored=int(authored.sum()),skin=int((~authored).sum()))
