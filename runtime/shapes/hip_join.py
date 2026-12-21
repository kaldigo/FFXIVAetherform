import numpy as np
from scipy.spatial import cKDTree
from compare_af_bases import closest_surface

def nearest(p,tri):
    _,i,b=closest_surface(p,tri)
    return np.einsum('ij,ijk->ik',b,tri[i])
def constrain(mesh,pos,features,zones,atlas):
    flat=mesh['flatPosition'];t=mesh['triangles'];sf=mesh['sourceFace']
    role=np.array([features['materialRoles'][str(int(k))]['role'] for k in mesh['sourceMaterial']])[sf]
    skin=t[role=='skin']
    tagged=np.zeros(len(mesh['sourceMaterial']),bool)
    for z in zones['zones']:
        if z['model']=='body-relative':tagged[z['sourceFaces']]=True
    cloth=t[(role=='cloth') & tagged[sf]]
    if not len(skin) or not len(cloth):return pos
    # Follow only skin boundary components with a genuine shared garment edge.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _,representative,labels=np.unique(flat.round(4),axis=0,return_index=True,return_inverse=True)
    def boundary(f):
        e=np.sort(labels[f][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        e,c=np.unique(e,axis=0,return_counts=True)
        return e[c==1]
    edge=boundary(skin)
    cloth_edges=boundary(t[role=='cloth'])
    common=set(map(tuple,edge)).intersection(map(tuple,cloth_edges))
    if not common:return pos
    _,component=connected_components(coo_matrix((np.ones(len(edge)),edge.T),shape=(len(representative),)*2),directed=False)
    selected=np.isin(component[edge[:,0]],component[np.array(list(common))[:,0]])
    rim=representative[np.unique(edge[selected])]
    ids=np.unique(t[role=='cloth'])
    dist_to_rim=cKDTree(flat[rim]).query(flat[ids])[0]
    ids=ids[(dist_to_rim<19)&(np.isin(ids,cloth)|(dist_to_rim<.01))]
    source=mesh['sourcePosition']
    on_skin=source[np.unique(sf[role=='skin'])]
    orig=np.linalg.norm(flat[ids]-nearest(flat[ids],on_skin),axis=1)
    orig[np.isin(labels[ids],np.unique(np.array(list(common))))]=0
    sel=orig<4
    ids=ids[sel];orig=orig[sel]
    if not len(ids):return pos
    from v4_deformation import contact_surface
    ref=contact_surface(atlas)
    v=pos[ids]
    u=v-nearest(v,ref);gap=np.linalg.norm(u,axis=1)
    # A shared vertex is a strong anchor. Offset folded cloth by its native gap.
    join=orig<.01
    wanted=np.where(join,1.10,np.maximum(.9,orig-.45))
    excess=np.maximum(gap-wanted,0)*np.clip((4-orig)/1.5,0,1)
    import v4_deformation as df
    excess[df.signed_samples(v,ref)<0]=0
    vector=-u*(excess/np.maximum(gap,.01))[:,None]
    # Spread movement across folds and skin copies, fade into free cloth.
    if not len(v):return pos
    tree=cKDTree(v)
    dist,ix=tree.query(pos,k=list(range(1,min(len(v),32)+1)))
    weight=np.exp(-.5*(dist/4)**2)*(1+35*join[ix])
    shift=(weight[:,:,None]*vector[ix]).sum(1)/np.maximum(1e-12,weight.sum(1))[:,None]
    shift*=np.clip((13-dist[:,0])/9,0,1)[:,None]
    pins=np.array(features.get('waistPins',[]),int)
    if len(pins):
        shift*=np.clip(cKDTree(pos[pins]).query(pos)[0]/10,0,1)[:,None]
    # Cap shared motion before the final skin cut against the true body.
    moving=np.unique(t[role=='cloth'])
    moving=moving[np.linalg.norm(shift[moving],axis=1)>.001]
    if len(moving):
        gap0=df.signed_samples(pos[moving],ref)
        gap1=df.signed_samples(pos[moving]+shift[moving],ref)
        floor=np.minimum(gap0,.55)
        bad=gap1<floor
        if bad.any():
            ratio=np.clip((gap0[bad]-floor[bad])/np.maximum(1e-8,gap0[bad]-gap1[bad]),0,1)
            d,idx=cKDTree(pos[moving[bad]]).query(pos,k=[1])
            shift*=1-(1-ratio[idx])*np.clip(1-d/6,0,1)
    print('source constraints',len(ids),join.sum(),len(moving),np.linalg.norm(shift,axis=1).max(),flush=True)
    return pos+shift



def wrap(fit, slot=None):
    def joined(mesh,features,zones,source,atlas,rings,maps):
        pos,prior,report=fit(mesh,features,zones,source,atlas,rings,maps)
        # Footwear keeps its own foot skin. The torso/leg skin-replacement
        # handoff would project a joined sandal onto the bare fitting body.
        result=pos if slot == '_sho' else constrain(mesh,pos,features,zones,atlas)
        if slot == '_dwn' and len(getattr(atlas.get('vanilla'), 'skin', ())):
            roles = np.array([features['materialRoles'][str(int(k))]['role']
                              for k in mesh['sourceMaterial']])[mesh['sourceFace']]
            faces = mesh['triangles']
            protected = np.zeros(len(result), bool)
            protected[faces[roles!='cloth']] = True
            if 'waist' in atlas:
                protected[atlas['waist'].ids] = True
            surface = atlas['targetPosition'][atlas['bodyTriangles']]
            result = clear_isolated_contacts(result, faces[roles=='cloth'], surface, protected)
        report['adjustedVertices']=int(np.sum(np.linalg.norm(result-pos,axis=1)>.001))
        return result,prior,report
    return joined


def clear_isolated_contacts(position, cloth, body, protected):
    """Translate a whole fold across a small contact, preserving coincident layers."""
    from scipy.sparse.csgraph import connected_components
    from v4_movement_export import cross
    from v4_deformation import signed_samples, face_cross
    if not len(cloth) or not len(body):
        return position
    vertices = body.reshape(-1,3)
    faces = np.arange(len(vertices)).reshape(-1,3)
    i,j,segments,_ = cross(vertices,faces,position,cloth)
    if not len(i):
        return position
    centre = segments.mean(1)
    tree = cKDTree(centre)
    # Dense coincident faces can generate a quadratic neighbour graph.
    if tree.count_neighbors(tree,6.) > 500000:
        return position
    _, labels = connected_components(tree.sparse_distance_matrix(tree,6.,output_type="coo_matrix"),directed=False)
    counts = np.bincount(labels)
    groups = np.flatnonzero((counts >= 3) & (counts <= 96))
    if not len(groups) or len(groups)>32:
        return position
    result = position
    moved = np.zeros(len(position), bool)
    for group in groups:
        hits = labels==group
        if np.ptp(centre[hits],axis=0).max()>20.:
            continue
        touched = np.unique(cloth[j[hits]])
        gap = signed_samples(result[touched], body)
        if not -7. <= gap.min() < -1.:
            continue
        origin = result[touched[gap.argmin()]]
        distance = np.linalg.norm(result-origin, axis=1)
        if np.any(distance[protected] < .01):
            continue
        # A bounded radial field moves all layers together. Test the full
        # affected patch, including faces sharing only one displaced corner.
        moving = (distance<24.) & ~protected
        if protected.any() and np.any(cKDTree(result[protected]).query(result[moving])[0] < .08):
            continue
        if np.any(moved & moving):
            continue
        active = np.flatnonzero(moving[cloth].any(1))
        delta = nearest(origin[None],body)[0]-origin
        delta *= 1.+1./max(np.linalg.norm(delta),.001)
        trial = result.copy()
        trial[moving] += (1.-(distance[moving,None]/24.)**2)**2*delta
        local = cloth[active]
        if np.any((face_cross(trial,local)*face_cross(result,local)).sum(1)<=0.):
            continue
        k,_,_,_ = cross(vertices,faces,trial,local)
        if len(k):
            continue
        def contacts(x):
            left,right,_,_ = cross(x,local,x,cloth)
            return set(zip(left,right))
        if contacts(trial) <= contacts(result):
            moved[local] = True
            result = trial
    return result
