"""Local contact evidence for verified opposing sides of a source shell."""
import numpy as np
from zone_native_shells import counterpart_contact

def classifier(mesh,face_zone,pairs,native_evidence):
    p,t,native=mesh['position'],mesh['triangles'],mesh['sourceFace'];first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3))
    families={tuple(sorted(map(int,face_zone[first[v]]))) for v in pairs};source=mesh.get('sourcePosition')
    n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
    def contact(a,b):
        if counterpart_contact(native_evidence,int(native[a]),int(native[b])):return True
        if source is None or tuple(sorted(map(int,face_zone[[a,b]]))) not in families or n[a]@n[b]>=-.98:return False
        # Opposing patches have already passed reciprocal position/rig/material
        # matching over their area. Limit their contact exemption to native
        # neighbours; a distant fold of those same zones is still a defect.
        return bool(np.linalg.norm(source[native[a],:,None]-source[native[b],None,:],axis=2).min()<.01)
    return contact
