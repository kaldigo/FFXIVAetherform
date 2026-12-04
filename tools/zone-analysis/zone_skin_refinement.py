"""Conforming local samples where a mapped skin chord turns through the body."""
import numpy as np
from normal_tessellation import split_cells
from clean_reference import normals


def inward_mapped_faces(mesh,binding,analysis):
    t=mesh['triangles'];ids=np.asarray(analysis['skinFace'],int)
    if not len(ids):return np.empty(0,int)
    trusted=binding.get('mappedUvBackedCorner',binding['sourceUvBackedCorner'])[ids].all(1)
    if 'nativeSkinFace' in binding:trusted&=~binding['nativeSkinFace'][ids]
    p=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],binding.get('offsetSourcePosition',mesh['position'])-binding['sourceAnchor'])
    native=mesh['sourcePosition'][mesh['sourceFace'][ids]]
    winding=np.sum(np.cross(native[:,1]-native[:,0],native[:,2]-native[:,0])*mesh['sourceNormal'][mesh['sourceFace'][ids]].mean(1),axis=1)
    normal=np.cross(p[t[ids,1]]-p[t[ids,0]],p[t[ids,2]]-p[t[ids,0]])
    outward=binding['targetBodyNormal'][t[ids]].mean(1)
    bad=(np.sum(normal*outward,axis=1)*np.sign(winding)<=0)&(abs(winding)>1e-10)&(np.linalg.norm(outward,axis=1)>1e-8)
    return ids[trusted&bad]


def split_mapped_faces(mesh,faces,mapped_uv=None):
    """Retain existing vertices and interpolate exact native cell lineage.

    Shared edges split on both sides, including a neighbouring cloth cell.
    Original corner positions, native domains, UV charts and rig data survive.
    """
    t=mesh['triangles'];base=len(mesh['position']);edges=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=-1)
    keys=edges[...,0].astype(np.int64)*base+edges[...,1];selected=np.unique(keys[np.asarray(faces,int)])
    edge=np.c_[selected//base,selected%base];index=np.searchsorted(selected,keys)
    marked=(index<len(selected))&(selected[np.minimum(index,len(selected)-1)]==keys)
    mids=base+index;mids[~marked]=0
    out=dict(mesh)
    for key in ['position','flatPosition','controlPosition','authoredCurveBaseline']:
        if key in mesh:out[key]=np.r_[mesh[key],mesh[key][edge].mean(1)]
    triangles,bary,parent=split_cells(out['position'],t,mesh['sourceBarycentric'],mesh['sourceFace'],mids,marked)
    owner=np.repeat(np.arange(len(t)),1+marked.sum(1))
    out.update(triangles=triangles,sourceBarycentric=bary,sourceFace=parent)
    for key in ['group','normalMapTarget','normalMapTargetValid']:
        if key in mesh:out[key]=mesh[key][owner]
    out['uv']=np.einsum('fci,fij->fcj',bary,mesh['sourceUv'][parent])
    out['weights']=np.einsum('fci,fij->fcj',bary,mesh['sourceWeights'][parent])
    out['normal']=normals(out['position'],triangles)[triangles]
    if mapped_uv is not None:
        _,local,_=split_cells(out['position'],t,np.tile(np.eye(3),(len(t),1,1)),np.arange(len(t)),mids,marked)
        out['refinementSkinUv']=np.einsum('fci,fij->fcj',local,mapped_uv[owner])
        out['refinedSkinVertex']=np.r_[mesh.get('refinedSkinVertex',np.zeros(base,bool)),np.ones(len(edge),bool)]
    return out,dict(refinedFaces=len(faces),conformingAffectedFaces=int(marked.any(1).sum()),addedVertices=len(edge),addedFaces=len(triangles)-len(t),edgeEndpoints=edge.tolist())
