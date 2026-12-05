"""Continue physical skin correspondence where native source UVs are absent."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from garment_geometry import operator
from reference_surface import evaluate
from compare_af_bases import closest_surface


def extend(mesh,analysis,atlas,binding,vertex,face,bary,target_controls,trusted):
    """Hold measured pins; extend displacement and project onto the AF surface.

    An estimated render chart is not a measured anatomical correspondence.
    Native body cuts and existing centre-line pins retain their authority.
    """
    p=mesh['position'];source=mesh.get('flatPosition',p);skin=np.asarray(analysis['skinFace'],int);t=mesh['triangles'][skin]
    ids=np.unique(vertex);known=np.zeros(len(p),bool);np.logical_or.at(known,vertex,trusted)
    known|=binding.get('canonicalBodyCutVertex',np.zeros(len(p),bool));known|=abs(source[:,0])<1e-3
    empty=np.zeros(len(vertex),bool)
    if known[ids].all():return face,bary,empty,dict(vertices=0)
    index=np.full(len(p),-1,int);index[ids]=np.arange(len(ids))
    targets=evaluate(target_controls,face,bary);target=np.zeros_like(p);count=np.zeros(len(p));np.add.at(target,vertex,targets);np.add.at(count,vertex,1);target[ids]/=count[ids,None]
    L,_=operator(p[ids],index[t]);_,component=connected_components(L);delta=target[ids]-p[ids];active=[];unanchored=0
    for label in np.unique(component):
        group=np.flatnonzero(component==label);pins=group[known[ids[group]]];free=group[~known[ids[group]]]
        if not len(free):continue
        if not len(pins):unanchored+=len(free);continue
        delta[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,pins]@delta[pins]);active.extend(free.tolist())
    if not active:return face,bary,empty,dict(vertices=0,unanchoredVertices=unanchored)
    local=np.asarray(active,int);free=ids[local];predicted=p[free]+delta[local]
    if not np.isfinite(predicted).all():raise ValueError('Nonfinite estimated skin correspondence')
    bf=binding['bodyFace'].copy();bb=binding['bodyBary'].copy();bt=atlas['bodyTriangles'];body=atlas['nativeTargetPosition'] if 'nativeTargetPosition' in atlas else atlas['targetPosition'];region=atlas['bodyRegion'][bf[free]]
    for label in np.unique(region):
        selected=np.flatnonzero(region==label);faces=np.flatnonzero(atlas['bodyRegion']==label)
        _,hit,bc=closest_surface(predicted[selected],body[bt[faces]]);bf[free[selected]]=faces[hit];bb[free[selected]]=bc
    changed=np.isin(vertex,free);result_face=face.copy();result_bary=bary.copy();result_face[changed]=bf[vertex[changed]];result_bary[changed]=bb[vertex[changed]]
    after=evaluate(target_controls,result_face,result_bary)
    return result_face,result_bary,changed,dict(method='Trusted physical displacement extended through source skin topology; regional AF surface projection',vertices=len(free),unanchoredVertices=unanchored,maximumChangeMm=float(np.linalg.norm(after-targets,axis=1).max()),centreAndTrustedPinsRetained=True)
