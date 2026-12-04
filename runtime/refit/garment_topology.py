"""Position aliases with separate orientation sheets for double-sided cloth."""
import numpy as np
from reference_surface import weld


def preserve_nonzero_primitives(source_position,vertices,triangles):
    """Do not let the positional alias tolerance collapse an authored cell."""
    original=np.asarray(source_position);flat=original.reshape(-1,3)
    source_active=np.linalg.norm(np.cross(original[:,1]-original[:,0],original[:,2]-original[:,0]),axis=1)>2e-10
    vertices=vertices.copy();triangles=triangles.copy()
    while True:
        p=vertices[triangles]
        bad=source_active&(np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)<=2e-10)
        if not bad.any():return vertices,triangles
        buckets=np.unique(triangles[bad]);new_vertices=vertices.tolist();changed=False
        for vertex in buckets:
            corners=np.flatnonzero(triangles.ravel()==vertex)
            points,group=np.unique(flat[corners],axis=0,return_inverse=True)
            if len(points)==1 and np.array_equal(points[0],vertices[vertex]):continue
            changed=True;new_vertices[vertex]=points[0].tolist();indices=[int(vertex)]
            for point in points[1:]:indices.append(len(new_vertices));new_vertices.append(point.tolist())
            triangles.ravel()[corners]=np.asarray(indices)[group]
        if not changed:raise ValueError('Native nonzero primitive could not retain its source corners')
        vertices=np.asarray(new_vertices)


def coalesce_nonrendering_aliases(vertices,triangles):
    """Drop only duplicate point aliases used exclusively by zero-area cells."""
    p=vertices[triangles]
    active=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)>2e-10
    used=np.unique(triangles[active]);unused=np.setdiff1d(np.arange(len(vertices)),used)
    if not len(used) or not len(unused):return vertices,triangles
    lookup={tuple(vertices[i]):int(i) for i in used};owner=np.arange(len(vertices))
    for i in unused:
        # Exact positional identity only: no nearest point or movement of skin,
        # cloth, rims, or a nonzero-area primitive is permitted here.
        if tuple(vertices[i]) in lookup:owner[i]=lookup[tuple(vertices[i])]
    keep=np.unique(owner);compact=np.full(len(vertices),-1,int);compact[keep]=np.arange(len(keep))
    return vertices[keep],compact[owner[triangles]]


def weld_garment(source):
    v,t=weld(source['sourcePosition']);v,t=preserve_nonzero_primitives(source['sourcePosition'],v,t)
    n=source['sourceNormal'].reshape(-1,3);ids=t.ravel();result=t.copy().ravel();vertices=v.tolist()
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
    return coalesce_nonrendering_aliases(np.array(vertices),result.reshape(t.shape))


def native_vertex_ids(native_triangles,control,count):
    bc=control['sourceBarycentric'].reshape(-1,3);corners=np.argmax(bc,axis=1);valid=bc.max(1)>1-1e-10;parent=np.repeat(control['sourceFace'],3)
    native=native_triangles[parent[valid],corners[valid]];refined=control['triangles'].ravel()[valid];lookup=np.full(count,-1,int);np.maximum.at(lookup,native,refined)
    if (lookup<0).any() or not np.array_equal(lookup[native],refined):raise ValueError('Native vertex aliases disagree with refinement lineage')
    return lookup
