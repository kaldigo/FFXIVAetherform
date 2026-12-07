"""A common body-derived waist driver for drapes and their cloth support bands.

The selected body atlas already contains any baked Customise+ shape. No garment
identity or equipped counterpart is required to construct this driver.
"""
import numpy as np


def waist_field(atlas):
    if 'sourceInterfaceEdges' not in atlas or not np.asarray(atlas['sourceInterfaceEdges']).size:
        return None
    source=atlas['mappedPosition'];target=atlas['targetPosition'];tri=atlas['bodyTriangles']
    interface=np.asarray(atlas['sourceInterfaceEdges']).reshape(-1,3)
    height=float(np.median(interface[:,1]));centre=interface.mean(0)
    radius=float(np.linalg.norm(interface[:,[0,2]]-centre[[0,2]],axis=1).max(initial=0))
    edges=np.unique(np.sort(tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    a,b=source[edges[:,0]],source[edges[:,1]]
    cross=((a[:,1]<=height)&(b[:,1]>height))|((b[:,1]<=height)&(a[:,1]>height))
    edges=edges[cross];a,b=a[cross],b[cross]
    u=(height-a[:,1])/(b[:,1]-a[:,1])
    ring=a+u[:,None]*(b-a)
    desired=target[edges[:,0]]+u[:,None]*(target[edges[:,1]]-target[edges[:,0]])
    # Wrists/arms can intersect the waist plane, but do not drive waist cloth.
    torso=np.linalg.norm(ring[:,[0,2]]-centre[[0,2]],axis=1)<1.5*radius
    ring,desired=ring[torso],desired[torso]
    _,ids=np.unique(np.round(ring,6),axis=0,return_index=True)
    ring,desired=ring[ids],desired[ids]
    if len(ring)<3:return None
    centre,end=ring.mean(0),desired.mean(0);scale=np.ones(3)
    for axis in (0,2):
        x=ring[:,axis]-centre[axis];y=desired[:,axis]-end[axis]
        if x@x<1e-9:return None
        scale[axis]=x@y/(x@x)
    if not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('Body waist correspondence has a nonpositive shared support scale')
    return dict(height=height,centre=centre,radius=float(np.linalg.norm(ring[:,[0,2]]-centre[[0,2]],axis=1).max()),
                scale=scale,translation=end-centre*scale,samples=len(ring))


def apply(mesh,candidate,binding,report,graph,atlas=None,driver=None):
    from zone_solve import join_carried
    base=dict(applied=False,garmentSelectorsUsed=False,usesSelectedBodyAtlas=True,
              uvChanged=False,topologyChanged=False,movementWeightsChanged=False)
    if driver is None:driver=waist_field(atlas)
    if driver is None:return candidate,dict(base,reason='No usable native waist interface')
    zones=report['zones'];fz=graph['faceZone'];p=mesh['position'];t=mesh['triangles']
    flat=mesh['nativeFlatPosition'];height,centre,radius=(driver[k] for k in ('height','centre','radius'))
    selected=set()
    for z in zones:
        if z.get('effectiveModel',z['model'])!='supported-sheet' or z.get('carrier'):continue
        roots=graph['roots'][z['id']]
        if not len(roots):continue
        c=flat[roots].mean(0)
        if abs(c[1]-height)<=radius and np.linalg.norm(c[[0,2]]-centre[[0,2]])<=2*radius:
            selected.add(z['id'])
    if not selected:return candidate,dict(base,reason='No waist-supported cloth')
    added=[]
    for z in zones:
        if z['id'] in selected or z.get('effectiveModel',z['model']) not in ('body-relative','carrier-relative'):continue
        vertices=np.unique(t[fz==z['id']]);points=flat[vertices]
        if not len(vertices):continue
        if points[:,1].min()<height-radius or points[:,1].max()>height+radius:continue
        if np.linalg.norm(points[:,[0,2]]-centre[[0,2]],axis=1).max()>2*radius:continue
        if binding['uvBackedVertex'][vertices].any():continue
        selected.add(z['id']);added.append(z['id'])
    pending=True
    while pending:
        pending=False
        for z in zones:
            if z.get('carrier',{}).get('zone') in selected and z['id'] not in selected:
                selected.add(z['id']);pending=True
    faces=np.isin(fz,list(selected));vertices=np.unique(t[faces]);lookup=np.full(len(p),-1,int)
    lookup[vertices]=np.arange(len(vertices))
    skin=np.array([zones[int(z)].get('effectiveModel',zones[int(z)]['model'])=='skin' for z in fz])
    fixed=np.asarray(binding['uvBackedVertex'],bool).copy();fixed[np.unique(t[skin])]=True
    fixed|=np.asarray(binding['canonicalBodyCutVertex'],bool)
    fixed[np.intersect1d(vertices,np.unique(t[~faces]))]=True
    q=candidate.copy();target=p[vertices]*driver['scale']+driver['translation']
    fraction=float(binding.get('bodyMorphFraction',1.))
    if fraction!=1.:target=p[vertices]+fraction*(target-p[vertices])
    q[vertices]=join_carried(p[vertices],lookup[t[faces]],target,candidate[vertices],fixed[vertices],length=25.)
    np.testing.assert_array_equal(q[fixed],candidate[fixed])
    if not np.isfinite(q).all():raise ValueError('Nonfinite shared support deformation')
    delta=np.linalg.norm(q-candidate,axis=1)
    return q,dict(base,applied=bool(np.any(delta>1e-8)),selectedZones=sorted(selected),clothSupportBands=added,
                  ringSamples=driver['samples'],waistHeightMm=height,supportBandHalfHeightMm=radius,
                  scale=driver['scale'].tolist(),translationMm=driver['translation'].tolist(),
                  changedVertices=int(np.count_nonzero(delta>1e-8)),maximumMovementMm=float(delta.max(initial=0)),
                  bodyMorphFraction=fraction,exactSkinUvAndTopologyJoinsRetained=True)
