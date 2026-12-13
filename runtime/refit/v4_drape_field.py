"""Share fitted sheet movement across nearby independently draped layers."""
import numpy as np
from compare_af_bases import closest_surface
from scipy.spatial import cKDTree

def carry(mesh,fit,drape,protected,spacing,z,report):
    t=mesh['triangles']
    mask=np.zeros(len(fit),bool)
    mask[np.unique(t[np.isin(z,report['drape'].get('automaticHandoff',{}).get('assembly_zones',[]))])]=True
    result=drape.copy()
    for group in report.get('driver',{}).get('draped_groups',[]):
        faces=t[np.isin(z,group['host_zones']+group['follower_zones'])]
        if not len(faces): continue
        ids=np.flatnonzero(~mask&~protected)
        if not len(ids): continue
        ids=ids[cKDTree(fit[np.unique(faces)]).query(fit[ids])[0]<spacing*2]
        if not len(ids): continue
        d,f,b=closest_surface(fit[ids],fit[faces])
        motion=np.einsum('ij,ijk->ik',b,(drape-fit)[faces[f]])
        # A passing corner alone does not make a zone part of the drape.
        owner=np.full(len(fit),-1)
        owner[t.ravel()]=np.repeat(z,3)
        near=np.bincount(owner[ids[d<3.]])
        count=np.bincount(owner[owner>=0])
        linked=np.flatnonzero(near>=np.maximum(3,.08*count[:len(near)]))
        weight=np.clip(2-2*d/spacing,0,1)
        # Neighbouring details need the same motion even across zone boundaries.
        anchors=ids[np.isin(owner[ids],linked)]
        if not len(anchors):continue
        nearby=cKDTree(fit[anchors]).query(fit[ids])[0]
        weight*=weight*(3-2*weight)*np.clip(2-nearby/spacing,0,1)
        result[ids]+=weight[:,None]*(fit[ids]+motion-drape[ids])
        print('Coupled vertices',sum(weight>0),flush=True)
    return result
