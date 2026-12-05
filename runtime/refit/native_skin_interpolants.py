"""Validate new skin samples against the original native-corner surface map.

Native UV pins and render charts stay fixed. An interpolated UV that folds in
the source body is replaced by interpolation between its valid native pins.
"""
import numpy as np
from clean_reference import normals
from reference_surface import patches,evaluate
from compare_af_bases import closest_surface

def repair(mesh,analysis,atlas,binding):
    if not len(analysis['skinFace']):return binding,dict(events=[],correctedVertices=[],originalNativePinsMoved=False,renderUvsChanged=False)
    b={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in binding.items()}
    t=mesh['triangles'];parent=mesh['sourceFace'];bc=mesh['sourceBarycentric'];bt=atlas['bodyTriangles'];mapped=atlas['mappedPosition'];target=atlas.get('nativeTargetPosition',atlas['targetPosition']);target_normal=atlas.get('nativeTargetNormal',atlas['targetNormal']);source_normal=normals(mapped,bt)
    sc=tc=None
    skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True;skin&=~b.get('nativeSkinFace',np.zeros(len(t),bool))
    native=mesh['sourcePosition'][parent];winding=np.sign(np.einsum('ni,ni->n',np.cross(native[:,1]-native[:,0],native[:,2]-native[:,0]),mesh['sourceNormal'][parent].mean(1)))
    native_vertex=np.zeros(len(mesh['position']),bool);native_vertex[np.unique(t[bc.max(2)>1-1e-10])]=True
    corrected=set();events=[]
    for iteration in range(8):
        position=b['sourceAnchor'];outward=np.einsum('ni,nij->nj',b['bodyBary'],source_normal[bt[b['bodyFace']]])
        cross=np.cross(position[t[:,1]]-position[t[:,0]],position[t[:,2]]-position[t[:,0]]);score=np.einsum('ni,ni->n',cross,outward[t].mean(1))*winding
        bad=np.flatnonzero(skin&(score<=0));bad_parents=np.unique(parent[bad]);proposals={};eligible=[]
        for original in bad_parents:
            cells=np.flatnonzero(parent==original);corners=[]
            for corner in range(3):
                hits=np.argwhere(bc[cells,:,corner]>1-1e-10)
                if not len(hits):break
                f,c=hits[0];corners.append(int(t[cells[f],c]))
            if len(corners)!=3:continue
            anchors=position[corners];normal=np.cross(anchors[1]-anchors[0],anchors[2]-anchors[0]);expected=outward[corners].mean(0)*winding[cells[0]]
            if normal@expected<=0:continue
            eligible.append(int(original))
            for f in cells:
                for c,v in enumerate(t[f]):
                    if native_vertex[v]:continue
                    proposals.setdefault(int(v),[]).append(bc[f,c]@anchors)
        ids=[];points=[]
        for v,values in proposals.items():
            values=np.asarray(values)
            if np.linalg.norm(values-values[0],axis=1).max()>1e-3:continue
            ids.append(v);points.append(values.mean(0))
        event=dict(iteration=iteration,inwardSourceCells=bad.tolist(),eligibleNativeParents=eligible,changedVertices=ids);events.append(event)
        if not ids:break
        if sc is None:sc,_=patches(mapped[bt],source_normal[bt],bt);tc,_=patches(target[bt],target_normal,bt)
        ids=np.asarray(ids);points=np.asarray(points);_,face,bary=closest_surface(points,mapped[bt]);source=evaluate(sc,face,bary);new_target=evaluate(tc,face,bary)
        delta=np.linalg.norm(new_target-b['effectiveTargetAnchor'][ids],axis=1)
        b['sourceAnchor'][ids]=source;b['targetAnchor'][ids]=new_target;b['effectiveTargetAnchor'][ids]=new_target;b['offsetSourcePosition'][ids]=source;b['bodyFace'][ids]=face;b['bodyBary'][ids]=bary;b['targetBodyNormal'][ids]=np.einsum('ni,nij->nj',bary,target_normal[face])
        corrected.update(ids.tolist());event['maximumMovementMm']=float(delta.max(initial=0))
        if delta.max(initial=0)<1e-7:break
    if not np.array_equal(b['effectiveTargetAnchor'][native_vertex],binding['effectiveTargetAnchor'][native_vertex]):raise ValueError('Native surface interpolation moved original native pins')
    if not np.array_equal(b['uv'],binding['uv']):raise ValueError('Native surface interpolation changed render UVs')
    return b,dict(events=events,correctedVertices=sorted(corrected),originalNativePinsMoved=False,renderUvsChanged=False,authority='Valid original native corner correspondence; source-body projection for folded interpolated UV interiors')

def install(output):
    from pathlib import Path
    import json
    import zone_binding,zone_refit
    destination=Path(output);destination.mkdir(exist_ok=True);original=zone_binding.bind;calls=0
    def bind(mesh,analysis,atlas,*args,**kwargs):
        nonlocal calls
        binding,report=original(mesh,analysis,atlas,*args,**kwargs);binding,audit=repair(mesh,analysis,atlas,binding)
        report['nativeSurfaceInterpolation']=audit
        (destination/f'call-{calls}.json').write_text(json.dumps(audit,indent=2));calls+=1
        return binding,report
    zone_binding.bind=bind;zone_refit.bind=bind

if __name__=='__main__':
    import sys,json
    from pathlib import Path
    case=Path(sys.argv[1]);cfg=json.loads((case/'output/config.json').read_text());mesh=dict(np.load(case/'output/geometry/source.npz'));binding=dict(np.load(case/'output/zones/bindings.npz'));atlas=dict(np.load(cfg['bodyAtlas']));zones=json.loads((case/'output/geometry/zones.json').read_text());fz=np.load(case/'output/geometry/constraint-graph.npz')['faceZone'];skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in fz]);after,report=repair(mesh,dict(skinFace=np.flatnonzero(skin)),atlas,binding)
    t=mesh['triangles'];q=after['effectiveTargetAnchor']+np.einsum('nij,nj->ni',after['bodyRotation'],after['offsetSourcePosition']-after['sourceAnchor']);native=mesh['sourcePosition'][mesh['sourceFace']];winding=np.sign(np.einsum('ni,ni->n',np.cross(native[:,1]-native[:,0],native[:,2]-native[:,0]),mesh['sourceNormal'][mesh['sourceFace']].mean(1)));cross=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]);score=np.einsum('ni,ni->n',cross,after['targetBodyNormal'][t].mean(1))*winding
    report['remainingInwardTargetCells']=np.flatnonzero(skin&(score<=0)).tolist();dest=case/'native-skin-interpolation-proof';dest.mkdir(exist_ok=False);(dest/'audit.json').write_text(json.dumps(report,indent=2));np.savez_compressed(dest/'bindings.npz',**after);print(json.dumps(report),flush=True)
