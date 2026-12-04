"""Target-aware internal skin-cell triangulation with fixed native boundaries."""
import json,time
from pathlib import Path
import numpy as np
from target_cell_diagonals import optimize
from clean_reference import normals

def apply(mesh,t,bary,changes):
    old=mesh['triangles'];result={**mesh,'triangles':t,'sourceBarycentric':bary}
    for key,array in mesh.items():
        if key.startswith('source') or key=='triangles' or array.ndim<2 or array.shape[:2]!=(len(old),3):continue
        after=array.copy()
        for row in changes:
            faces=row['faces'];values={int(vertex):array[f,c] for f in faces for c,vertex in enumerate(old[f])}
            for f in faces:after[f]=np.asarray([values[int(vertex)] for vertex in t[f]])
        result[key]=after
    result['normal']=normals(mesh['position'],t)[t]
    return result

def install(atlas_path,output):
    import zone_refit
    from zone_binding import bind
    original=zone_refit.prepare_source;out=Path(output);out.mkdir(exist_ok=True)
    def prepare(*args,**kwargs):
        result=original(*args,**kwargs);start=time.perf_counter();folder=Path(args[4]);mesh=dict(np.load(folder/'source.npz'));zones=json.loads((folder/'zones.json').read_text());graph=zone_refit.load_graph(folder);t=mesh['triangles']
        skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']]);analysis=dict(skinFace=np.flatnonzero(skin).tolist(),bodyRelativeFace=np.flatnonzero([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model']) in ('body-relative','articulated-shell') for z in graph['faceZone']]).tolist(),inputHashes={str(folder/'source.npz'):zone_refit.digest(folder/'source.npz')})
        if not skin.any():
            (out/'audit.json').write_text(json.dumps(dict(invalidMappedSkinCells=[],changes=[],addedVertices=0,addedTriangles=0,sourceVertexPositionsChanged=False,nativeParentBoundariesChanged=False,seconds=time.perf_counter()-start),indent=2));return result
        binding,_=bind(mesh,analysis,np.load(atlas_path),'ffxiv-mirrored-skin');target=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],binding['offsetSourcePosition']-binding['sourceAnchor'])
        expected=binding['targetBodyNormal'][t].mean(1);native=mesh['sourcePosition'][mesh['sourceFace']];winding=np.sign(np.einsum('ni,ni->n',np.cross(native[:,1]-native[:,0],native[:,2]-native[:,0]),mesh['sourceNormal'][mesh['sourceFace']].mean(1)));expected*=winding[:,None]
        trusted=binding['uvBackedVertex'][t].all(1)&binding.get('mappedUvBackedCorner',binding['sourceUvBackedCorner']).all(1)
        if 'nativeSkinFace' in binding:trusted&=~binding['nativeSkinFace']
        cross=np.cross(target[t[:,1]]-target[t[:,0]],target[t[:,2]]-target[t[:,0]]);bad=np.flatnonzero(skin&trusted&(np.einsum('ni,ni->n',cross,expected)<=0)&(abs(winding)>0))
        cells,bary,changes=optimize(mesh,target,binding['targetBodyNormal'],bad)
        if changes:
            corrected=apply(mesh,cells,bary,changes);np.savez_compressed(folder/'source.npz',**corrected)
            # Native emission must use the same tessellation as the fitter.
            np.savez_compressed(folder/'reconstruction/normal-map-reference.npz',**corrected)
        (out/'audit.json').write_text(json.dumps(dict(invalidMappedSkinCells=bad.tolist(),changes=changes,addedVertices=0,addedTriangles=0,sourceVertexPositionsChanged=False,nativeParentBoundariesChanged=False,seconds=time.perf_counter()-start),indent=2))
        return result
    zone_refit.prepare_source=prepare
