"""Keep native skin charts outside the supplied body's geometric domain.

A torso/leg atlas ends at its open cuts. Projecting fingers or toes onto those
cuts destroys the surface and cannot supply a valid texture correspondence.
"""
import numpy as np
from compare_af_bases import closest_surface


def native_skin_parts(mesh,skin_faces,atlas):
    skin_faces=np.asarray(skin_faces,int)
    if not len(skin_faces):return np.empty(0,int),[]
    p=atlas['sourcePosition'];t=atlas['sourceTriangles']
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    unique,count=np.unique(edges,axis=0,return_counts=True)
    boundary={tuple(e) for e in unique[count==1]}
    edge_boundary=np.array([[tuple(sorted((int(row[(k+1)%3]),int(row[(k+2)%3])))) in boundary for k in range(3)] for row in t])
    raw=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'][skin_faces],mesh['sourcePosition'][mesh['sourceFace'][skin_faces]])
    distance,face,bary=closest_surface(raw.reshape(-1,3),p[t])
    local=p[t[face]];edge=np.linalg.norm(local-local[:,[1,2,0]],axis=2).max(1)
    outside=((bary<1e-6)&edge_boundary[face]).any(1)&(distance>np.maximum(2.,.5*edge))
    source_parts=mesh.get('sourceMesh',np.zeros(len(mesh['sourcePosition']),int))
    parts=source_parts[mesh['sourceFace'][skin_faces]];retained=[];records=[]
    for part in np.unique(parts):
        selected=parts==part;bad=outside.reshape(-1,3)[selected]
        if not bad.any():continue
        retained.extend(skin_faces[selected].tolist())
        records.append(dict(sourcePart=int(part),faces=int(selected.sum()),outsideCorners=int(bad.sum()),maximumDistanceMm=float(distance.reshape(-1,3)[selected].max()),policy='native skin chart and geometric offsets beyond open body cuts'))
    return np.asarray(retained,int),records
