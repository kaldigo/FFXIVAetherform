"""Compile source zones onto reconstructed cells by exact native barycentric lineage.

Support aliases are topological addresses, never a nearest-position weld.
Material UV corners and native submesh/shape lineage remain in the mesh payload.
"""
import numpy as np
from zone_surfaces import recover


def compile_constraints(source,report,mesh):
    if report['sourceHash']!=source.source_hash:raise ValueError('Zone source hash differs')
    if 'sourceModelHash' in mesh and str(mesh['sourceModelHash'])!=source.source_hash:raise ValueError('Reconstruction belongs to another native source')
    if 'sourcePosition' in mesh and not np.allclose(mesh['sourcePosition'],source.position[source.triangles],rtol=0,atol=1e-6):raise ValueError('Native face order or source geometry differs')
    parent=np.asarray(mesh['sourceFace'],int);bc=np.asarray(mesh['sourceBarycentric'],float)
    if parent.shape!=(len(mesh['triangles']),) or bc.shape!=(len(parent),3,3):raise ValueError('Missing exact native cell lineage')
    if parent.min(initial=0)<0 or parent.max(initial=0)>=len(source.triangles):raise ValueError('Native parent outside source')
    if not np.isfinite(bc).all() or bc.min(initial=0)<-1e-8 or not np.allclose(bc.sum(2),1,atol=1e-8):raise ValueError('Invalid native barycentric addresses')
    surface=recover(source);native_label=np.full(len(source.triangles),-1,int)
    for zone in report['zones']:
        faces=np.asarray(zone['sourceFaces'],int)
        if np.any(native_label[faces]>=0):raise ValueError('Overlapping source zones')
        native_label[faces]=zone['id']
    if np.any(native_label[parent]<0):raise ValueError('Unassigned reconstructed native face')
    # Reconstruction owns the geometry topology. Recovered native seam aliases
    # identify support families, but may have distinct reconstructed offsets.
    # Welding them here would erase layer separation and invalidate UV corners.
    native_to_dense={};edge_to_dense={}
    for f,(original,bary) in enumerate(zip(parent,bc)):
        for c,weights in enumerate(bary):
            live=np.flatnonzero(weights>1e-8);ids=surface['triangles'][original,live]
            old=int(mesh['triangles'][f,c])
            if len(live)==1:native_to_dense.setdefault(int(ids[0]),set()).add(old)
            elif len(live)==2:edge_to_dense.setdefault(tuple(sorted(map(int,ids))),set()).add(old)
    out=dict(mesh,sourceMaterialName=np.asarray(source.material));old_vertex=np.arange(len(mesh['position']))
    roots={}
    for z in report['zones']:
        raw=z['support']['vertices'];missing=[v for v in raw if v not in native_to_dense]
        if missing:raise ValueError('Reconstruction omitted native support roots')
        found={d for v in raw for d in native_to_dense[v]}
        for edge in z['support'].get('edges',[]):found.update(edge_to_dense.get(tuple(sorted(edge)),set()))
        roots[z['id']]=np.asarray(sorted(found),int)
    order=sorted(report['zones'],key=lambda z:-z['areaMm2']);seen=set()
    for z in order:
        if z.get('carrier') and z['carrier']['zone'] not in seen:raise ValueError('Carrier graph is cyclic or not area-ordered')
        seen.add(z['id'])
    return out,dict(faceZone=native_label[parent],roots=roots,order=[z['id'] for z in order],oldVertex=old_vertex,nativeVertexToDense=native_to_dense),dict(geometryTopologyUnchanged=True,geometryVertices=len(old_vertex),sourceHash=source.source_hash,manualSelectorsUsed=False)
