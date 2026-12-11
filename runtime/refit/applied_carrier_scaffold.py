"""Build applied layers from their source carrier, avoiding a second scaffold.

The carrier already contains the reconstructed curvature. Applying another
independent curved scaffold to an applied detail can push it through its host.
Source positions, barycentric addresses and the analyzed carrier define this
surface; material UVs, topology and native controller data are retained.
"""
import numpy as np
from compare_af_bases import closest_surface
from zone_solve import triangle_frames


def apply(mesh,report,face_zone):
    zones=report['zones'];t=mesh['triangles'];flat=mesh['nativeFlatPosition']
    p=mesh['position'];q=p.copy();events=[];protected=np.asarray(mesh['fixedNativeVertex'],int)
    # Separate material vertices can be the same native contour endpoint.
    # Transporting only the applied copy invents a gap that the later shared
    # attachment correctly closes. Keep those proven coincident endpoints as
    # reconstruction controls; the remaining applied surface still follows
    # its carrier. No vertex or movement field is welded here.
    joined=[]
    for vertices,weights,offset in zip(mesh.get('boundarySpacingVertex',[]),
                                      mesh.get('boundarySpacingWeight',[]),
                                      mesh.get('boundarySpacingOffset',[])):
        positive=np.flatnonzero(weights>1e-12);negative=np.flatnonzero(weights<-1e-12)
        if len(positive)!=1 or len(negative)!=1 or np.any(offset!=0):continue
        a,b=int(vertices[positive[0]]),int(vertices[negative[0]])
        if np.array_equal(flat[a],flat[b]) and np.array_equal(p[a],p[b]):joined.extend([a,b])
    joined=np.unique(np.asarray(joined,int))
    for zone in sorted(zones,key=lambda z:-z['areaMm2']):
        carrier=zone.get('carrier',{})
        if carrier.get('kind')!='applied-carrier':continue
        faces=np.flatnonzero(face_zone==zone['id']);parent=np.flatnonzero(face_zone==carrier['zone'])
        if not len(faces) or not len(parent):raise ValueError('Applied carrier has missing source cells')
        vertices=np.unique(t[faces]);shared=np.intersect1d(vertices,np.unique(t[face_zone!=zone['id']]))
        _,hit,bary=closest_surface(flat[vertices],flat[t[parent]]);hit=parent[hit]
        source=np.einsum('ni,nij->nj',bary,flat[t[hit]])
        target=np.einsum('ni,nij->nj',bary,q[t[hit]])
        rotation=triangle_frames(q[t[hit]])@triangle_frames(flat[t[hit]]).transpose(0,2,1)
        desired=target+np.einsum('nij,nj->ni',rotation,flat[vertices]-source)
        held=np.isin(vertices,np.r_[shared,protected,joined]);desired[held]=q[vertices[held]]
        previous=q[vertices].copy();q[vertices]=desired
        events.append(dict(zone=int(zone['id']),carrier=int(carrier['zone']),vertices=len(vertices),exactControls=int(held.sum()),maximumMovementMm=float(np.linalg.norm(desired-previous,axis=1).max(initial=0))))
    result=dict(mesh);result['position']=q
    np.testing.assert_array_equal(q[protected],p[protected])
    np.testing.assert_array_equal(q[joined],p[joined])
    if np.any(q!=p):
        if mesh['normal'].ndim==3:
            from garment_shading import corner_normals
            result['normal']=corner_normals(mesh,q)
        else:
            from clean_reference import normals
            result['normal']=normals(q,t)
    return result,dict(appliedLayers=events,protectedNativePositionsByteExact=True,
                       nativeCoincidentJoinControls=len(joined),
                       sourceTopologyChanged=False,sourceUvChanged=False)
