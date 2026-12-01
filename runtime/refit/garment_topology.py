"""Position aliases with separate orientation sheets for double-sided cloth."""
import numpy as np
from reference_surface import weld


def weld_garment(source):
    v,t=weld(source['sourcePosition']);n=source['sourceNormal'].reshape(-1,3);ids=t.ravel();result=t.copy().ravel();vertices=v.tolist()
    tri=source['sourcePosition'];g=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);g/=np.maximum(np.linalg.norm(g,axis=1),1e-12)[:,None]
    _,inverse,count=np.unique(np.sort(t,axis=1),axis=0,return_inverse=True,return_counts=True);double=count[inverse]>1
    tags=np.where(np.sum(np.repeat(g,3,axis=0)*n,axis=1)>=0,1,-1)
    for vertex in range(len(v)):
        corners=np.flatnonzero(ids==vertex);ns=n[corners];opposed=(ns@ns.T<-.5).any();mixed_duplicate=double[corners//3].any() and np.ptp(tags[corners])>0
        if not opposed and not mixed_duplicate:continue
        clusters=[]
        for corner in corners:
            choices=[k for k,(normal,tag,_) in enumerate(clusters) if normal@n[corner]>=-.05 and (not mixed_duplicate or tag==tags[corner])]
            if choices:k=choices[0]
            else:
                index=vertex if not clusters else len(vertices)
                if clusters:vertices.append(v[vertex].tolist())
                clusters.append((n[corner],tags[corner],index));k=len(clusters)-1
            result[corner]=clusters[k][2]
    return np.array(vertices),result.reshape(t.shape)


def native_vertex_ids(native_triangles,control,count):
    bc=control['sourceBarycentric'].reshape(-1,3);corners=np.argmax(bc,axis=1);valid=bc.max(1)>1-1e-10;parent=np.repeat(control['sourceFace'],3)
    native=native_triangles[parent[valid],corners[valid]];refined=control['triangles'].ravel()[valid];lookup=np.full(count,-1,int);np.maximum.at(lookup,native,refined)
    if (lookup<0).any() or not np.array_equal(lookup[native],refined):raise ValueError('Native vertex aliases disagree with refinement lineage')
    return lookup
