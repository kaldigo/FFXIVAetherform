"""Bind a selected body to native stock and generate post-Customize+ rings."""
from pathlib import Path
import hashlib,json,os,sys,tempfile,time
import numpy as np
HERE=Path(__file__).resolve().parent
from context_shape import LAB,HOME,ENGINE,request
from reference_surface import field
from native_rings import sections
from v4_body_rings import predict
from compare_af_bases import closest_surface
RACES=dict(female='0201',standard='0101',highlander='0301')

def vanilla(key):
    pieces=[]
    for slot in ['top','dwn']:
        race=RACES[key]
        # The Highlander lower source is the inherited c0101 game model
        # after the c0101 -> c0301 human.pbd deformation.
        f=Path(request['stock']['_'+slot])
        info=json.loads(f.read_text())
        raw=Path(info['sourcePath']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==info['sha256'].lower()
        for m in info['levels'][0]['meshes']:
            tri=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
            pieces.append((field(raw,m,0)[tri,:3]*1000,field(raw,m,4)[tri,:2],
                           np.full(len(tri),'b0001' in m['material']),np.full(len(tri),slot)))
    return tuple(map(np.concatenate,zip(*pieces)))

def frame(p):
    flat=p.reshape(-1,3)
    return np.array([abs(flat[:,0]).max()/470,flat[:,1].max()/1446,flat[:,1].max()/1446])


from v4_body_rings import sample_ring, TorsoSections, section_center
from scipy.ndimage import gaussian_filter1d
ANGLES=np.arange(64)*np.pi/32

def crotch(mesh):
    # Work in body-relative coordinates. Retain exact triangle addresses.
    v=mesh.reshape(-1,3)
    t=np.arange(len(v)).reshape(-1,3)
    # Intersect with the sagittal plane to locate the bifurcation.
    a=v
    b=np.roll(mesh,-1,axis=1).reshape(-1,3)
    i=(a[:,0]>0)!=(b[:,0]>0)
    d=b[i]-a[i]
    seam=a[i]-d*(a[i,0]/d[:,0])[:,None]
    y=seam[seam[:,1]>460,1].min()
    if not 550<y<900:raise ValueError('Unresolved leg bifurcation')
    return y

def male_sections(mesh,shared,hip=None):
    v=mesh.reshape(-1,3)
    t=np.arange(len(v)).reshape(-1,3)
    y=crotch(mesh)
    result={}
    def cut(name,h,c,n,r,step=30,side=0):
        try:
            p,_,f,b,axis=sample_ring(np.asarray(c),np.asarray(n,float),v,v,t,ANGLES,r,step)
        except ValueError:
            return
        if side and (p[:,0]*side).min()<.2:return
        result[name,h]=(f,b,axis)
    # Find the last continuous ribcage section before lateral rays enter the arms.
    sec=TorsoSections(v,t,ANGLES,(0,0))
    chest=1090.
    for h in np.arange(1040.25,1251,10):
        try:r=sec.sample(h)[0]
        except ValueError:break
        if max(r[0],r[32])>195 or np.abs(np.diff(r)).max()>38:break
        chest=h
    if hip is not None:
        # Bridge the full distance between the thigh bifurcation and the
        # waist. Scale the section bounds to the pelvis, independently of height.
        for h in np.arange(895.25,hip-1,-10):
            cut('torso',h,[0,h,0],[0,1,0],260,46)
    for h in np.arange(905.25,1281,10):
        cut('torso',h,[0,h,0],[0,1,0],205,34)
    for h in np.arange(1310.25,1431,10):
        cut('shoulders-neck',h,[0,h,-25],[0,1,0],172,32)
    for branch,pitch,start in [('upper-breast',25,chest-60.25),('lower-breast',-16,chest-60.25)]:
        for h in np.arange(start,start+71,10):
            cut(branch,round(h-start),[0,h,0],[0,1,-np.tan(np.deg2rad(pitch))],255,36)
    for side,s in [('left',-1),('right',1)]:
        # Fit a centreline from transverse arm sections clear of the torso.
        arm=mesh[(mesh[:,:,1]>770).all(1)]
        arm=arm[:,:,[1,0,2]]*[1,s,1]
        centers=[]
        for h in np.arange(190.25,436,10):
            sl=arm[(arm[:,:,1].min(1)<=h)&(arm[:,:,1].max(1)>h)]
            if len(sl):
                centers.append([h,*section_center(sl,h)])
        x,u,w=np.asarray(centers).T
        cy=np.polynomial.Polynomial.fit(x,u,2)
        cz=np.polynomial.Polynomial.fit(x,w,2)
        for h in np.arange(135.25,466,5):
            mix=np.clip((h-155)/65,0,1)
            axis=[s,mix*cy.deriv()(h)-(1-mix)*.176,mix*cz.deriv()(h)]
            cut(side+('-angled-shoulder' if h<250 else '-arm'),h,[s*h,cy(h),cz(h)],axis,156,35)
        leg=mesh[(mesh[:,:,0]*s>0).all(1)]
        for h in np.arange(155.25,846,10):
            if h>shared-12:break
            sl=leg[(leg[:,:,1].min(1)<=h)&(leg[:,:,1].max(1)>h)]
            if not len(sl):continue
            x,z=section_center(sl,h)
            cut(side+'-leg',h,[x,h,z],[0,1,0],168,36,s)
        for j in range(1,25):
            h=shared-12+((905 if hip is None else min(905,shared+65))-shared+12)*j/24
            cut(side+'-hip-transition',j,[x,h,z],[s*(min((y if hip is None else shared)-1,h)-h)/abs(x),1,0],188,40,s)
    return result

def root(mesh):
    # Sample both lower slopes on a fixed atlas search band, then follow the fit.
    v=mesh.reshape(-1,3)
    sec=TorsoSections(v,np.arange(len(v)).reshape(-1,3),ANGLES,(0,0))
    ys=np.arange(1080.25,1295,3)
    radii=np.stack([sec.sample(h)[0] for h in ys])
    out=[]
    for cols in (slice(18,24),slice(9,15)):
        profile=gaussian_filter1d(radii[:,cols].mean(1),3)
        peak=np.argmax(profile[24:])+24
        slope=np.gradient(profile,ys)
        j=12+np.argmax(slope[12:peak])
        out.append(float(ys[j]-12 if slope[j]>.22 else 1170.25))
    return np.array(out)

def female_sections(mesh,shift):
    # A monotone search coordinate follows the lower slope, fading to zero
    # across the back, at the armholes and away from the chest.
    v=mesh.copy()
    x,y,z=v.transpose(2,0,1)
    amount=np.interp(x,[-30,30],shift)
    front=np.clip((z-5)/55,0,1)*np.clip((150-abs(x))/45,0,1)
    y-=amount*front*np.clip(1-abs(y-1170)/125,0,1)
    g,keys=sections(v)
    return {k:(g['source_face'][j],g['source_barycentric'][j],g['oriented_axis'][j]) for k,j in keys.items()}

def rings(src,dst,key,registration_seed=False):
    scale=frame(src)
    a,b=src/scale,dst/scale
    notes={}
    if key=='female':
        lo,hi=root(a),root(b)
        notes=dict(sourceRoot=lo.tolist(),targetRoot=hi.tolist())
        left=female_sections(a,[0,0])
        right=female_sections(b,np.clip(hi-lo,-52,52))
    else:
        shared=min(crotch(a),crotch(b))
        # The offline registration seed pairs each neutral crease independently.
        # Garment motion keeps the outer thigh at shared physical heights.
        hip=None if registration_seed else max(crotch(a),crotch(b))+3
        left=male_sections(a,crotch(a) if registration_seed else shared,hip)
        right=male_sections(b,crotch(b) if registration_seed else shared,hip)
    keys=[k for k in left if k in right]
    names=np.array([k[0] for k in keys])
    counts={str(k):int((names==k).sum()) for k in np.unique(names)}
    if len(counts)!=12:raise ValueError(counts)
    data=dict(branch=names,station=np.array([k[1] for k in keys]))
    for name,surface,bank in [('source',src,left),('target',dst,right)]:
        f,bc,n=map(np.array,zip(*(bank[k] for k in keys)))
        data[name+'_face']=f
        data[name+'_barycentric']=bc
        data[name]=np.einsum('...i,...ij->...j',bc,surface[f])
        if name=='source':data['oriented_axis']=n
        assert np.isfinite(data[name]).all() and bc.min()>-1e-6
    return data,dict(counts=counts,**notes)



def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)

def transform(m,matrices):
    if not matrices:return
    names=m['bones']
    active=m['weights'].max(0)>0
    missing=set(names[active])-matrices.keys()
    if missing:raise ValueError(f'No rig transform for {missing}')
    bank=np.array([matrices.get(k,np.eye(4)[:,:3].ravel()) for k in names]).reshape(-1,12)
    w=m['weights']
    total=w.sum(1)
    used=total>0
    mv=(w[used]@bank/total[used,None]).reshape(-1,4,3)
    if np.min(np.linalg.det(mv[:,:3]))<1e-7:raise ValueError('Invalid skin transform')
    p=m['positions'].astype(float)
    p[used]=np.einsum('ni,nij->nj',p[used],mv[:,:3])+1000*mv[:,3]
    n=m['normals'].astype(float)
    n[used]=np.linalg.solve(mv[:,:3],n[used,:,None])[:,:,0]
    m.update(positions=p,normals=n/np.maximum(1e-12,np.linalg.norm(n,axis=1,keepdims=True)))

def female_atlas(path,body,fit):
    a=read(path/'atlas.npz')
    ref=read(path/'fitting-body.npz')
    t=a['bodyTriangles']
    def weld(m):
        tri=m['triangles']
        np.testing.assert_array_equal(a['targetUv'],m['uv'][tri])
        points=np.empty_like(a['targetPosition'],dtype=float)
        points[t]=m['positions'][tri]
        np.testing.assert_allclose(points[t],m['positions'][tri],atol=.001,rtol=0)
        return points,m['normals'][tri]
    p,n=weld(fit)
    q,r=weld(body)
    a.update(targetPosition=p,targetNormal=n,nativeTargetPosition=q,nativeTargetNormal=r)
    ref.update(position=p,normal=n,sourcePosition=q,sourceNormal=r,
               weights=fit['weights'][fit['triangles']],boneNames=fit['bones'])
    return a,ref

def registration(key,stock):
    from shape_registration import register
    template=read(HOME/'defaults'/key/'fitting.npz')
    p,t=template['positions'],template['triangles']
    digest=hashlib.sha256()
    for data in (p,t,stock):
        digest.update(np.ascontiguousarray(data).tobytes())
    for file in (Path(__file__),HERE/'shape_registration.py',ENGINE/'v4_body_rings.py'):
        digest.update(file.read_bytes())
    cache=LAB/(key+'-'+digest.hexdigest()+'.npz')
    if cache.exists():return read(cache)
    g,_=rings(stock,p[t],key,registration_seed=True)
    moved=predict(stock.reshape(-1,3),g,32)[0].reshape(stock.shape)
    _,face,bary=closest_surface(p,moved)
    initial=np.einsum('ij,ijk->ik',bary,stock[face])
    mapped,dist,face,bary=register(p,t,stock,initial)
    result=dict(mapped=mapped,dist=dist,face=face,bary=bary,triangles=t)
    with tempfile.NamedTemporaryFile(dir=LAB,delete=False) as tmp:
        np.savez_compressed(tmp,**result)
    os.replace(tmp.name,cache)
    return result

def male_atlas(key,stock,uv,skin,slots,body,fit):
    # Geometry candidates on vanilla. Keep skin UVs separate from clothing.
    base=registration(key,stock)
    p,t=fit['positions'],fit['triangles']
    np.testing.assert_array_equal(t,base['triangles'])
    mapped,dist,face,bary=(base[k] for k in ('mapped','dist','face','bary'))
    visible=body['positions'][body['triangles']]
    gap,vf,vb=closest_surface(p,visible)
    pos=body['positions']
    seam=np.linalg.norm(pos[body['torsoRing']]-pos[body['legsRing']],axis=1)
    a=dict(sourcePosition=stock.reshape(-1,3),sourceTriangles=np.arange(stock.size//3).reshape(-1,3),
           sourceUv=uv,sourceUvValid=skin,sourceRegion=slots,mappedPosition=mapped,bodyTriangles=t,
           targetPosition=p,targetNormal=fit['normals'][t],bodyRegion=body['group'][vf[t[:,0]]],
           sourceFace=face,sourceBarycentric=bary,visibleFace=vf,visibleBarycentric=vb,
           visibleUv=body['uv'][body['triangles']],visibleDistance=gap,sourceResidual=dist)
    ref=dict(position=p,normal=a['targetNormal'],triangles=t,weights=fit['weights'][t],
             boneNames=fit['bones'],group=a['bodyRegion'])
    def normal(tri):
        return np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    q=normal(mapped[t])
    diagnostics=dict(waistMaxMm=float(seam.max()),collapsed=int((np.linalg.norm(q,axis=1)<1e-6).sum()),
                     orientationFlags=int(((q*normal(p[t])).sum(1)<0).sum()),
                     projectionMm=np.percentile(dist,[50,95,100]).tolist(),
                     skinUVSupportedVertices=int(skin[face].sum()))
    return a,ref,diagnostics

def run(key,path,output,matrices=None):
    start=time.perf_counter()
    models={name:read(path/(name+'.npz')) for name in ('body','fitting','attachment','hands','feet')
            if (path/(name+'.npz')).exists()}
    body,fit=models['body'],models['fitting']
    if key!='female':
        from scipy.sparse import csr_matrix
        op=csr_matrix((fit['values'],fit['col'],fit['row']),shape=(len(fit['positions']),len(fit['bodyIds'])))
        np.testing.assert_allclose(op@body['positions'][fit['bodyIds']]+fit['offset'],fit['positions'],atol=.0001,rtol=0)
    for m in models.values():
        transform(m,matrices)
    if matrices and key!='female':
        fit['offset']=fit['positions']-op@body['positions'][fit['bodyIds']]
    stock,uv,skin,slots=vanilla(key)
    target=fit['positions'][fit['triangles']]
    g,report=rings(stock,target,key)
    report.update(layout=key,customized=bool(matrices),paired=len(g['branch']),
                  triangles=len(target),ringStageSeconds=time.perf_counter()-start)
    if key=='female':
        atlas,ref=female_atlas(path,body,fit)
    else:
        atlas,ref,diag=male_atlas(key,stock,uv,skin,slots,body,fit)
        report.update(diag)
    for label,surface in [('source',stock),('target',target)]:
        f=g[label+'_face']
        bc=g[label+'_barycentric']
        np.testing.assert_allclose(np.einsum('...i,...ij->...j',bc,surface[f]),g[label],atol=1e-6)
    output.mkdir(exist_ok=True,parents=True)
    for optional in ('attachment','hands','feet'):
        if optional not in models and (output/(optional+'.npz')).exists():
            raise FileExistsError('Use a new output directory for changed accessories')
    for name,m in dict(models,atlas=atlas,rings=g,**{'fitting-body':ref}).items():
        np.savez_compressed(output/(name+'.npz'),**m)
    report['seconds']=time.perf_counter()-start
    report['selection']=json.loads((path/'selection.json').read_text())
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(key,report['paired'],report.get('orientationFlags'),report.get('collapsed'),round(report['seconds'],2),flush=True)
    return report
