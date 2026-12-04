"""Keep undefined geometric averages from merging distinct render-normal domains."""
import sys
from pathlib import Path
import numpy as np
from clean_reference import normals as _legacy_normals

def angle_vectors(v,t):
    p=v[t];cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);size=np.linalg.norm(cross,axis=1)
    if np.any(size<1e-12):raise ValueError('Collapsed rendering face has no geometric normal')
    face=cross/size[:,None];weighted=[]
    for k in range(3):
        a=p[:,(k+1)%3]-p[:,k];b=p[:,(k+2)%3]-p[:,k]
        la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
        if np.any(la<1e-12) or np.any(lb<1e-12):raise ValueError('Collapsed rendering edge has no geometric direction')
        angle=np.arccos(np.clip(np.sum((a/la[:,None])*(b/lb[:,None]),axis=1),-1,1));weighted.append(face*angle[:,None])
    return np.stack(weighted,axis=1),face,size

def robust_normals(v,t,_original=_legacy_normals):
    try:return _original(v,t)
    except ValueError:
        vectors,face,area=angle_vectors(v,t);result=np.zeros_like(v)
        for k in range(3):np.add.at(result,t[:,k],vectors[:,k])
        length=np.linalg.norm(result,axis=1);zero=np.flatnonzero(length<1e-12)
        for vertex in zero:
            incident=np.flatnonzero((t==vertex).any(1))
            result[vertex]=face[incident[np.argmax(area[incident])]] if len(incident) else [0.,1.,0.]
        return result/np.linalg.norm(result,axis=1)[:,None]

def corner_normals(mesh,position=None):
    v=mesh['position'] if position is None else position;t=mesh['triangles']
    updated=robust_normals(v,t)[t]
    vectors,_,_=angle_vectors(v,t);raw=np.zeros_like(v)
    for k in range(3):np.add.at(raw,t[:,k],vectors[:,k])
    zero=np.linalg.norm(raw,axis=1)<1e-12;affected=zero[t]
    if not affected.any():return updated
    required=('sourceBarycentric','sourceNormal','sourcePosition','sourceFace')
    if not all(key in mesh for key in required):raise ValueError('Ambiguous render normals require source shading domains')
    parent=mesh['sourceFace'];ref=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourceNormal'][parent]);ref/=np.maximum(np.linalg.norm(ref,axis=2,keepdims=True),1e-20)
    raw_tri=mesh['sourcePosition'][parent];native=np.cross(raw_tri[:,1]-raw_tri[:,0],raw_tri[:,2]-raw_tri[:,0]);winding=np.sign(np.einsum('fi,fci->fc',native,ref));winding[winding==0]=1.
    ff,cc=np.where(affected);keys=np.c_[t[ff,cc],np.rint(ref[ff,cc]*1e8).astype(np.int64)]
    _,inverse=np.unique(keys,axis=0,return_inverse=True);oriented=vectors[ff,cc]*winding[ff,cc,None];sums=np.zeros((int(inverse.max())+1,3));np.add.at(sums,inverse,oriented)
    lengths=np.linalg.norm(sums,axis=1)
    for group in np.flatnonzero(lengths<1e-12):
        members=np.flatnonzero(inverse==group);sums[group]=oriented[members[np.argmax(np.linalg.norm(oriented[members],axis=1))]]
    sums/=np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1e-20);updated[ff,cc]=sums[inverse]
    return updated

def overlay(engine,destination):
    source=(Path(engine)/'tools/zone-analysis/zone_refit.py').read_text()
    source=source.replace('from clean_reference import normals','from clean_reference import normals\nfrom source_normal_domains import corner_normals')
    marker="mesh['normal']=normals(mesh['position'],mesh['triangles'])[mesh['triangles']]";assert source.count(marker)==1
    source=source.replace(marker,"mesh['normal']=corner_normals(mesh)")
    marker="'normal':normals(position,t)[t]";assert source.count(marker)==1
    source=source.replace(marker,"'normal':corner_normals(mesh,position)")
    source=source.replace("ROOT=Path(__file__).resolve().parents[2]",'ROOT=Path('+repr(str(Path(engine).resolve()))+')')
    (Path(destination)/'zone_refit.py').write_text(source)

def install():
    import clean_reference
    original=clean_reference.normals
    if original is robust_normals:return
    for module in list(sys.modules.values()):
        if module is None or module.__name__==__name__:continue
        for key,value in list(vars(module).items()):
            if value is original:setattr(module,key,robust_normals)
