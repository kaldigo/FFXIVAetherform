"""Retain native collapsed UV closures without inventing a curved surface."""
import numpy as np


def detect(source):
    p=source['sourcePosition'];edges=np.linalg.norm(p-p[:,[1,2,0]],axis=2)
    # Relative conditioning at native float32 precision, not a garment-scale
    # distance threshold. Positive, well-conditioned narrow faces stay active.
    bad=(edges.max(1)>0)&(edges.min(1)<np.finfo(np.float32).eps*edges.max(1))
    if 'sourceShapeFace' in source:bad&=source['sourceShapeFace']<0
    return bad


def protect(analysis,control,bad):
    ids=np.unique(control['triangles'][bad[control['sourceFace']]])
    result=dict(analysis)
    for key in ('reconstructionProtectedVertices','reconstructionHardVertices'):
        result[key]=sorted(set(result.get(key,[]))|set(map(int,ids)))
    return result,dict(nativeFaces=np.flatnonzero(bad).tolist(),protectedSamples=int(len(ids)),nativeTopologyRetained=True,renderChartsRetained=True,alternateShapePrimitivesExcluded=True)


def lock_controls(controls,source,triangles,bad,linear):
    """Keep closure edges shared with neighbouring patches and their interior linear."""
    if not bad.any():return controls
    size=int(triangles.max())+1
    edges=np.sort(triangles[bad][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);keys=edges[:,0]*size+edges[:,1]
    for exponent in controls:
        if max(exponent)==2:
            corners=np.flatnonzero(np.array(exponent)>0);edge=np.sort(triangles[:,corners],axis=1)
            selected=np.isin(edge[:,0]*size+edge[:,1],keys)
            controls[exponent][selected]=linear[exponent][selected]
    controls[1,1,1][bad]=source['sourcePosition'][bad].mean(1)
    return controls
