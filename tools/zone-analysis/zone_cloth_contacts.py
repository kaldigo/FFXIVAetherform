"""Source-addressed ordering between independent clothing sheets.

Layer evidence is separate from a carrier or fastening. The source side is
retained even for inward normals and for surfaces farther apart than a seam.
"""
import numpy as np
from scipy.spatial import cKDTree
from compare_af_bases import point_triangle


def cloth_contacts(mesh,face_zone,report,radius=80.,neighbors=128,paired_sheets=()):
    p,t=mesh['position'],mesh['triangles'];tri=p[t];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(n,axis=1);n/=np.maximum(area[:,None],1e-12)
    zones=report['zones'];sheet=np.array([zones[z]['sheet'] for z in face_zone]);skin=np.array([zones[z].get('effectiveModel',zones[z]['model'])=='skin' for z in face_zone]);active=(~skin)&(area>1e-10);host=np.flatnonzero(active)
    if not len(host):return empty()
    # Include each retained native corner and one interior representative of
    # every native cell. Refinement does not multiply the detection workload.
    first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3))
    vertices=np.asarray(mesh.get('sourceNativeVertex',np.unique(t[active])),int);vertices=vertices[(vertices>=0)&(vertices<len(p))];vertices=vertices[first[vertices]<len(t)];vf=first[vertices];use=active[vf];vertices,vf=vertices[use],vf[use]
    vb=np.eye(3)[np.argmax(t[vf]==vertices[:,None],axis=1)]
    native=mesh.get('sourceFace',np.arange(len(t)));centre_bc=np.mean(mesh.get('sourceBarycentric',np.tile(np.eye(3),(len(t),1,1))),axis=1)
    order=np.lexsort((np.linalg.norm(centre_bc-1/3,axis=1),native));_,index=np.unique(native[order],return_index=True);cf=order[index];cf=cf[active[cf]]
    sample_face=np.r_[vf,cf];sample_bary=np.r_[vb,np.full((len(cf),3),1/3)];points=np.einsum('ni,nij->nj',sample_bary,tri[sample_face])
    tree=cKDTree(tri[host].mean(1));rows=[]
    for start in range(0,len(points),128):
        sample=points[start:start+128];sf=sample_face[start:start+128];_,candidate=tree.query(sample,k=min(neighbors,len(host)));candidate=np.asarray(candidate).reshape(len(sample),-1);faces=host[candidate]
        distance,bary=point_triangle(sample[:,None],tri[faces]);offset=sample[:,None]-np.einsum('nki,nkij->nkj',bary,tri[faces]);signed=np.einsum('nkj,nkj->nk',offset,n[faces]);valid=(sheet[faces]!=sheet[sf,None])&(distance<=radius)&(abs(signed)>1e-3)&(abs(signed)>.6*distance)&(abs(np.einsum('nj,nkj->nk',n[sf],n[faces]))>.35)
        for a,b in paired_sheets:
            valid&=~(((sheet[sf,None]==a)&(sheet[faces]==b))|((sheet[sf,None]==b)&(sheet[faces]==a)))
        for j in range(len(sample)):
            choices=[]
            for other in np.unique(sheet[faces[j,valid[j]]]):
                possible=np.flatnonzero(valid[j]&(sheet[faces[j]]==other));k=possible[np.argmin(distance[j,possible])];choices.append((distance[j,k],k))
            for d,k in sorted(choices)[:4]:
                a=start+j;b=int(faces[j,k]);gap=float(abs(signed[j,k]));direction=1. if signed[j,k]>0 else -1.
                rows.append((int(sample_face[a]),sample_bary[a],b,bary[j,k],direction,gap,float(d)))
    if not rows:return empty()
    return dict(childFace=np.array([r[0] for r in rows]),childBary=np.array([r[1] for r in rows]),hostFace=np.array([r[2] for r in rows]),hostBary=np.array([r[3] for r in rows]),sign=np.array([r[4] for r in rows]),sourceGapMm=np.array([r[5] for r in rows]),sourceDistanceMm=np.array([r[6] for r in rows]))


def empty():return dict(childFace=np.array([],int),childBary=np.empty((0,3)),hostFace=np.array([],int),hostBary=np.empty((0,3)),sign=np.array([]),sourceGapMm=np.array([]),sourceDistanceMm=np.array([]))
