"""Source-backed, camera-independent exterior layer breakthrough probes."""
import numpy as np
from triangle_ray_tree import TriangleRayTree
from mesh_crossings import crossing_pairs
from zone_contact_geometry import proper_mask
from native_precision_contact_neighborhood import uncertainty

def find(source_tri,current_tri,face_zone,zones,relationships):
    tree=TriangleRayTree(current_tri);source_trees={};rows=[];tested_faces=0
    samples=np.r_[np.eye(3),np.full((1,3),1/3),np.array([[.5,.5,0],[0,.5,.5],[.5,0,.5]])]
    fake_tri=np.arange(3*len(current_tri)).reshape(-1,3);flat=current_tri.reshape(-1,3)
    by_face={}
    for relation in relationships:
        if relation.get('kind'):continue
        family={relation['parent']};changed=True
        while changed:
            changed=False
            for z in zones:
                c=z.get('carrier',{})
                if c.get('kind')=='applied-carrier' and c.get('zone') in family and z['id'] not in family:family.add(z['id']);changed=True
        outer=np.flatnonzero(face_zone==relation['child']);inner=np.flatnonzero(np.isin(face_zone,list(family)))
        hit=crossing_pairs(current_tri[outer],current_tri[inner]);pairs=np.c_[outer[hit[:,0]],inner[hit[:,1]]]
        pairs=pairs[proper_mask(flat,fake_tri,pairs)]
        for a,b in pairs:by_face.setdefault((int(b),relation['child']),[]).append(int(a))
    for (face,outer_zone),hosts in by_face.items():
        src=source_tri[face];dst=current_tri[face]
        sn=np.cross(src[1]-src[0],src[2]-src[0]);qn=np.cross(dst[1]-dst[0],dst[2]-dst[0])
        if min(np.linalg.norm(sn),np.linalg.norm(qn))<1e-12:continue
        sn/=np.linalg.norm(sn);qn/=np.linalg.norm(qn)
        host=source_tri[hosts];hn=np.cross(host[:,1]-host[:,0],host[:,2]-host[:,0]);hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1e-20)
        if float(np.median(hn@sn))<.8:continue
        tested_faces+=1
        if outer_zone not in source_trees:
            ids=np.flatnonzero(face_zone==outer_zone);source_trees[outer_zone]=(ids,TriangleRayTree(source_tri[ids]))
        ids,reference_tree=source_trees[outer_zone];eps=2*uncertainty(dst)
        for bc in samples:
            point=bc@dst
            if tree.first(point,qn,minimum=eps) is not None:continue
            reference=reference_tree.first(bc@src,sn,minimum=-eps)
            if reference is None:continue
            host,gap,bary=reference
            rows.append(dict(face=face,bary=bc.tolist(),sourceHostFace=int(ids[host]),sourceHostBary=bary.tolist(),
                sourceGapMm=max(0.,gap),nativeGridBoundMm=eps,positionMm=point.tolist(),direction=qn.tolist()))
    return rows,dict(sourceBackedExteriorSamples=len(rows),sourceBackedFaces=len({s['face'] for s in rows}),
        forwardFacingContactFacesTested=tested_faces,manualMasksUsed=False)
