"""Update skin geometry normals and deform authored clothing shading domains."""
import numpy as np
from reference_surface import unit


def corner_normals(source,position,authored_faces=None):
    t=source['triangles'];parent=source['sourceFace'];b=source['sourceBarycentric']
    authored=unit(np.einsum('fci,fij->fcj',b,source['sourceNormal'][parent]));v=t.ravel()
    material=np.repeat(source['sourceMaterial'][parent],3);part=np.repeat(source['sourceMesh'][parent],3)
    key=np.c_[v,material,part,np.rint(authored.reshape(-1,3)*1e5).astype(np.int64)];_,group=np.unique(key,axis=0,return_inverse=True)
    q=position[t];face=unit(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]));total=np.zeros((group.max(initial=-1)+1,3))
    values=np.repeat(face[:,None],3,axis=1)
    if authored_faces is not None and np.any(authored_faces):
        ids=np.flatnonzero(authored_faces);rest=source['position'][t[ids]];target=q[ids]
        def frame(tri):
            a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];cross=np.cross(a,b);area=np.linalg.norm(cross,axis=1)
            if np.any(area<1e-12):raise ValueError('Degenerate face cannot transport authored shading')
            return np.stack([a,b,cross/np.sqrt(area)[:,None]],axis=2)
        # Normals are covectors: inverse-transpose the source-to-refit map.
        # This retains authored clothing shading (including thin folded hems)
        # while responding to rotation and anisotropic shape changes.
        deformation=frame(target)@np.linalg.inv(frame(rest))
        values[ids]=unit(np.linalg.solve(deformation.transpose(0,2,1)[:,None],authored[ids,...,None])[...,0])
    for k in range(3):
        a=unit(q[:,(k+1)%3]-q[:,k]);c=unit(q[:,(k+2)%3]-q[:,k]);angle=np.arccos(np.clip(np.sum(a*c,axis=1),-1,1));np.add.at(total,group.reshape(-1,3)[:,k],values[:,k]*angle[:,None])
    if np.any(np.linalg.norm(total,axis=1)<1e-12):raise ValueError('Undefined normal within a source smoothing domain')
    return unit(total)[group].reshape(-1,3,3)
