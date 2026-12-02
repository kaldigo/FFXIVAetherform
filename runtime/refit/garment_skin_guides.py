"""Close body-relative cloth keeps its source offset from actual garment skin."""
import numpy as np
from compare_af_bases import closest_surface
from reference_surface import unit


def frame(tri):
    x=unit(tri[:,1]-tri[:,0]);z=unit(np.cross(x,tri[:,2]-tri[:,0]));y=unit(np.cross(z,x));return np.stack([x,y,z],axis=2)


def guides(position,triangles,initial,skin,body_cloth,fixed,limit_mm=8.):
    if not skin.any() or not body_cloth.any():return np.array([],int),np.empty((0,3))
    vertices=np.unique(triangles[body_cloth]);vertices=vertices[~fixed[vertices]]
    if not len(vertices):return vertices,np.empty((0,3))
    host=triangles[skin];distance,f,b=closest_surface(position[vertices],position[host]);nearest=np.einsum('ni,nij->nj',b,position[host[f]]);offset=position[vertices]-nearest
    source_frame=frame(position[host[f]]);gap=np.sum(offset*source_frame[:,:,2],axis=1);keep=(distance<=limit_mm)&(gap>.01)&(gap>.5*distance)
    vertices=vertices[keep];f=f[keep];b=b[keep];offset=offset[keep];source_frame=source_frame[keep]
    target_frame=frame(initial[host[f]]);rotation=target_frame@source_frame.transpose(0,2,1)
    return vertices,np.einsum('ni,nij->nj',b,initial[host[f]])+np.einsum('nij,nj->ni',rotation,offset)


def coherent_guides(position,triangles,initial,skin,body_cloth,fixed,limit_mm=8.):
    """Extend skin-relative correction across analyzed body-relative cloth.

    Hanging zones and fixed attachments cannot move in the extension. The
    caller still enforces source joins after applying these soft guides.
    """
    sparse_ids,sparse_target=guides(position,triangles,initial,skin,body_cloth,fixed,limit_mm)
    if not len(sparse_ids):return sparse_ids,sparse_target
    from garment_boundary_spacing import project
    body=np.unique(triangles[body_cloth]);ids=body[~fixed[body]]
    extension_fixed=np.ones(len(position),bool);extension_fixed[ids]=False
    empty=dict(vertices=np.empty((0,4),int),weights=np.empty((0,4)),offset=np.empty((0,3)))
    extended,_=project(position,triangles,initial,empty,extension_fixed,length_mm=60.,point_guides=(sparse_ids,sparse_target))
    return ids,extended[ids]
