"""Transfer skin shading by resolved render face and cloth movement after simplification."""
import numpy as np
def unit(v):
    length=np.linalg.norm(v,axis=-1,keepdims=True)
    if np.any(~np.isfinite(length)) or np.any(length<1e-10):raise ValueError('undefined normal')
    return v/length

def update_skin(draw,reference):
    source=reference['sourceNormal']
    corners=[c for face in draw['faces'] for c in face['corners']]
    if not corners:return
    ids=np.array([c['afFace'] for c in corners])
    weights=np.array([c['afBary'] for c in corners])
    assert np.allclose(weights.sum(1),1)
    normals=unit(np.einsum('ij,ijk->ik',weights,source[ids]))
    for c,n in zip(corners,normals):c['normal']=n.tolist()

def update_cloth(draw,original):
    # Rotate the previous shading by the remaining geometric change only.
    # Groups split at authored normal boundaries and at different source parts.
    corners=[c for face in draw['faces'] for c in face['corners']]
    if not corners:return
    ids=np.array([c['group'] for c in corners])
    before=original[ids].reshape(-1,3,3)
    after=np.array([c['positionMm'] for c in corners]).reshape(-1,3,3)
    n=unit(np.array([c['normal'] for c in corners]))
    _,g=np.unique(np.c_[ids,np.rint(n*1.e5)],axis=0,return_inverse=True)
    g=g.ravel()
    def fans(tri):
        area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        total=np.zeros((g.max()+1,3))
        np.add.at(total,g,np.repeat(area,3,axis=0))
        return total[g]
    a,b=fans(before),fans(after)
    ok=np.minimum(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))>1.e-8
    a,b=unit(a[ok]),unit(b[ok])
    k=np.cross(a,b)
    cos=(a*b).sum(1,keepdims=True)
    delta=np.cross(k,n[ok])
    n[ok]=unit(n[ok]+np.where(cos>0,delta+np.cross(k,delta)/np.maximum(1+cos,1e-8),0))
    for c,value in zip(corners,n):c['normal']=value.tolist()
