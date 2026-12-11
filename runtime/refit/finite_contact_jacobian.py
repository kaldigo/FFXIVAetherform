"""Derivative of a material witness's projected finite-host clearance."""
import numpy as np
from contact_frame_jacobian import frame_gradient
from finite_projected_contacts import witness_jacobian

def fast_witness_jacobian(points,bc,source,axis,coordinates,zero_rest=None,source_minimum=None):
    from zone_solve import triangle_frames
    from zone_contact_geometry import barycentric
    child,host=points;n=triangle_frames(host[None])[0]@coordinates
    e1=host[1]-host[0];e2=host[2]-host[0];normal=np.cross(e1,e2);den=float(normal@n)
    if abs(den)<=1e-10*np.linalg.norm(normal):raise ValueError('Parallel finite contact projection')
    point=bc@child;gap=(point-host[0])@normal/den;projected=point-gap[:,None]*n
    hb=np.stack([barycentric(p,host) for p in projected]);raw=(bc@source[0]-hb@source[1])@axis;rest=np.clip(raw,0.,.01) if source_minimum is None else np.full(len(bc),source_minimum)
    if zero_rest is not None:rest=np.where(zero_rest,0.,rest)
    v=projected-host[0];g1=np.cross(e2,v);g2=np.cross(v,e1)
    gh=np.stack((-g1-g2-normal,g1,g2),axis=1)
    frame=frame_gradient(np.broadcast_to(host,(len(bc),3,3)),np.broadcast_to(normal,(len(bc),3)),np.broadcast_to(coordinates,(len(bc),3)))
    gh=(gh-gap[:,None,None]*frame)/den
    gradient=np.concatenate((bc[:,:,None]*normal/den,gh),axis=1)
    interior=(raw>1e-10)&(raw<.01-1e-10) if source_minimum is None else np.zeros(len(bc),bool)
    if zero_rest is not None:interior&=~zero_rest
    if interior.any():
        _,numeric=witness_jacobian(points,bc[interior],source,axis,coordinates,None if zero_rest is None else zero_rest[interior])
        gradient[interior]=numeric
    return gap-rest,gradient
