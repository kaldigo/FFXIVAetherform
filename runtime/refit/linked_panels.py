"""Apply a single displacement field to two overlapping drape assemblies."""
import numpy as np
from v4_deformation import contact_surface
from scipy.spatial import cKDTree
from shared_panel import Stack, smooth, field


def multi(mesh, zones, groups):
    if len(groups) != 2:
        return None
    labels = np.full(len(mesh['sourcePosition']), -1)
    for row in zones['zones']:
        labels[row['sourceFaces']] = row['id']
    face_zones = labels[mesh['sourceFace']]
    layers = [np.unique(mesh['triangles'][np.isin(face_zones, g['host_zones'] + g['follower_zones'])])
              for g in groups]
    small, large = sorted(layers, key=len)
    p = mesh['flatPosition']
    if not len(small) or np.mean(cKDTree(p[large]).query(p[small])[0] < 8.) < .5:
        return None
    combined = {key: sum((g[key] for g in groups), [])
                for key in ('host_zones', 'follower_zones')}
    return Stack(mesh, zones, combined)


def coupled(s,x,width=30.,margin=22.,eps=.02):
    p=s.flat
    t=s.t
    d=s.core
    # A shared field evaluated on source corners, continued into the surrounding
    # joined garment for a narrow band to avoid tearing across the support.
    distances=cKDTree(p[d]).query(p)[0]
    moving=distances < 2*margin
    ids=np.flatnonzero(moving)
    delta=field(p[ids],p[d],x[d]-p[d],width)
    q=np.zeros_like(p)
    q[ids]=delta
    use=np.flatnonzero(moving[t].any(1))
    native=s.mesh['sourcePosition'][s.mesh['sourceFace'][use]]
    ix=cKDTree(p).query(native.reshape(-1,3))[1].reshape(-1,3)
    proposed=x.copy()
    proposed[t[use]]=p[t[use]]+s.mesh['sourceBarycentric'][use]@q[ix]
    w=smooth((2*margin-distances)/margin)
    w[np.unique(t[s.skin])]=0.
    result=x+w[:,None]*(proposed-x)
    # Separate opposing render surfaces by a sub-pixel numerical tolerance.
    normal=np.zeros_like(p)
    a,b,c=p[t].transpose(1,0,2)
    cross=np.cross(b-a,c-a)
    for j in range(3):
        np.add.at(normal,t[:,j],cross)
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1.e-9)
    return result+eps*w[:,None]*normal

def overlapping(mesh,zones,features,groups):
    s=multi(mesh,zones,groups)
    if s is None:return
    native_skin=np.array([features['materialRoles'][str(int(k))]['role']=='skin' for k in mesh['sourceMaterial']])
    s.skin=native_skin[mesh['sourceFace']]
    return s


def clear_body(stack, atlas, neutral, fitted, original):
    """Propagate skin clearance through the same local garment neighbourhood."""
    from v4_quality import signed_samples,samples_for
    from compare_af_bases import closest_surface
    t=stack.t
    moved=np.linalg.norm(original-fitted,axis=1)>.0001
    faces=np.flatnonzero(moved[t].any(1)&~stack.skin)
    body=contact_surface(atlas)
    src=atlas['vanilla']
    near=faces[signed_samples(fitted[t[faces]].mean(1),body)<3.]
    if not len(near):
        return fitted
    M=samples_for(near,stack.flat,t,src)
    pos=M@fitted
    gaps=signed_samples(pos,body)+M.allowed_depth
    bad=gaps<-.05
    if not bad.any():
        return fitted
    _,j,_=closest_surface(pos[bad],body)
    a,b,c=body[j].transpose(1,0,2)
    u=np.cross(b-a,c-a)
    u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1.e-10)
    # Extend the strongest nearby correction, with a smooth falloff, to
    # every layer at the same source location.
    pts=(M@stack.flat)[bad]
    depth=.22-gaps[bad]
    correction=np.zeros_like(fitted)
    norm=np.zeros(len(fitted))
    tree=cKDTree(stack.flat)
    for i in range(0,len(pts),128):
        mat=tree.sparse_distance_matrix(cKDTree(pts[i:i+128]),36.,output_type='coo_matrix')
        w=depth[i+mat.col]*smooth((36.-mat.data)/28.)
        np.maximum.at(norm,mat.row,w)
        np.add.at(correction,mat.row,w[:,None]**3*u[i+mat.col])
    norm[np.unique(t[stack.skin])]=0.
    return fitted+correction*norm[:,None]/np.maximum(np.linalg.norm(correction,axis=1,keepdims=True),1e-12)

def resolve(mesh, position, zones, features, atlas, report):
    """Apply after draping, before closure, contact and the saved mesh audit."""
    groups = report.get('driver', {}).get('draped_groups', [])
    driver = overlapping(mesh, zones, features, groups)
    if driver is None:
        return position
    neutral = coupled(driver, mesh['position'])
    fitted = clear_body(driver, atlas, neutral, coupled(driver, position), position)
    mesh['position'] = neutral
    report['linkedPanels'] = dict(groups=len(groups), vertices=int(len(driver.ids)))
    return fitted
