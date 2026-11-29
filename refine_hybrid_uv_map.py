"""Trace v1 mapping errors and build a separate symmetry-constrained candidate."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
import build_hybrid_uv_map as h
from compare_af_bases import closest_surface
from clean_reference import graph,normals
from reference_surface import write_obj

OUT=Path('outputs/hybrid-uv-map-v2')
PRIOR=Path('outputs/hybrid-uv-map-v1')
KEYS=['stock_top','stock_legs','lunar_top','lunar_legs','sunset','socialite_top','socialite_legs','viera_top','viera_legs']

def donor_bias(uv,p,stock_uv,stock_p):
    """Extend measured garment-vs-stock shape bias across each donor UV sheet."""
    u,inv=np.unique(uv.reshape(-1,2).round(9),axis=0,return_inverse=True);t=inv.reshape(-1,3)
    v=np.zeros((len(u),3));count=np.bincount(inv)
    np.add.at(v,inv,p.reshape(-1,3));v/=count[:,None]
    reference,known=h.locate(stock_uv,u,stock_p);delta=np.zeros_like(v);delta[known]=reference[known]-v[known]
    edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]]
    length=np.linalg.norm(u[edges[:,0]]-u[edges[:,1]],axis=1)
    ii=np.r_[edges[:,0],edges[:,1]];jj=np.r_[edges[:,1],edges[:,0]];w=np.tile(1/np.maximum(length,1e-6),2)
    A=coo_matrix((w,(ii,jj)),shape=(len(u),len(u))).tocsr();L=diags(np.asarray(A.sum(1)).ravel())-A
    _,labels=connected_components(A,directed=False);supported=np.isin(labels,np.unique(labels[known]))
    missing=np.flatnonzero(~known&supported);fixed=np.flatnonzero(known)
    if len(missing):delta[missing]=spsolve(L[missing][:,missing].tocsc(),-L[missing][:,fixed]@delta[fixed])
    result=(v+delta)[t]
    return result,dict(vertices=len(u),sharedStockVertices=int(known.sum()),unsupportedVertices=int((~supported).sum()),biasMm=h.stats(np.linalg.norm(delta,axis=1)))

def plane_bind(points,v,t,groups):
    """Closest surface address at the requested X, using exact plane sections.

    Unlike unconstrained nearest projection this cannot move a centreline
    sideways. Every returned point still lies on an original vanilla triangle.
    """
    fs=np.flatnonzero(np.char.startswith(groups,'legs'));tri=v[t[fs]]
    low=tri.min(1);high=tri.max(1);result=np.zeros_like(points);face=np.zeros(len(points),int);bary=np.zeros_like(points)
    eye=np.eye(3)
    for k,q in enumerate(points):
        ids=np.flatnonzero((low[:,0]<=q[0]+1e-10)&(high[:,0]>=q[0]-1e-10)&(low[:,1]<q[1]+50)&(high[:,1]>q[1]-50)&(low[:,2]<q[2]+50)&(high[:,2]>q[2]-50))
        if not len(ids):raise ValueError('No local vanilla surface at constrained X')
        p=tri[ids];hits=[];weights=[];valid=[]
        for i,j in [(0,1),(1,2),(2,0)]:
            span=p[:,j,0]-p[:,i,0]
            f=np.divide(q[0]-p[:,i,0],span,out=np.zeros(len(p)),where=abs(span)>1e-14)
            ok=(abs(span)>1e-14)&(f>=-1e-10)&(f<=1+1e-10);f=np.clip(f,0,1)
            hits.append(p[:,i]+f[:,None]*(p[:,j]-p[:,i]));weights.append(eye[i]+f[:,None]*(eye[j]-eye[i]));valid.append(ok)
        best=np.inf;chosen=None
        for i,j in [(0,1),(1,2),(2,0)]:
            d=hits[j]-hits[i];den=np.sum(d*d,axis=1);valid_pair=valid[i]&valid[j]&(den>1e-20)
            f=np.divide(np.sum((q-hits[i])*d,axis=1),den,out=np.zeros(len(p)),where=den>1e-20);f=np.clip(f,0,1)
            pp=hits[i]+f[:,None]*d;distance=np.sum((pp-q)**2,axis=1);distance[~valid_pair]=np.inf
            at=int(distance.argmin())
            if distance[at]<best:
                best=distance[at];chosen=(fs[ids[at]],weights[i][at]+f[at]*(weights[j][at]-weights[i][at]))
        if chosen is None:raise ValueError('Degenerate plane-section binding')
        face[k],bary[k]=chosen;result[k]=bary[k]@v[t[face[k]]]
    assert np.max(abs(result[:,0]-points[:,0]),initial=0)<1e-8
    return result,face,bary

def centre_trace(v,t,p,mode):
    tri=v[t];c=tri.mean(1)
    select=(tri[...,0].min(1)<=0)&(tri[...,0].max(1)>=0)&(c[:,1]>800)&(c[:,1]<955)&(mode[t]==2).any(1)
    source=[];target=[];faces=[]
    for f in np.flatnonzero(select):
        for i,j in [(0,1),(1,2),(2,0)]:
            a,b=tri[f,i],tri[f,j]
            if (a[0]*b[0]<=0) and abs(a[0]-b[0])>1e-14:
                w=-a[0]/(b[0]-a[0]);source.append(a+w*(b-a));target.append(p[t[f,i]]+w*(p[t[f,j]]-p[t[f,i]]));faces.append(f)
    return np.asarray(source),np.asarray(target),np.asarray(faces),np.flatnonzero(select)

def defects(p,t,vf,slots):
    vp=vf['position'];vt=vf['triangles']
    _,f,_,_=h.bind(p[t].mean(1),vp,vt,vf['group'],slots)
    n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    normal=np.cross(vp[vt[f,1]]-vp[vt[f,0]],vp[vt[f,2]]-vp[vt[f,0]])
    return (np.sum(n*normal,axis=1)<-1e-8)|(np.linalg.norm(n,axis=1)<1e-9)

def repair_free_joins(p,v,t,vf,slots,stock,estimate,centre_ids,scale,avg,mirror_face,mirror_bary):
    """Relax only untrusted joins; reapply symmetry and the plane constraint."""
    p=p.copy();vp=vf['position'];vt=vf['triangles'];estids=np.flatnonzero(estimate)
    bad=defects(p,t,vf,slots[t[:,0]]);start=int(bad.sum());active=np.zeros(len(v),bool);active[np.unique(t[bad])]=True
    for _ in range(3):active|=(avg@active.astype(float))>0
    active[centre_ids[stock[centre_ids]]]=False
    active&=~stock
    # Include exact mirror counterparts in a local repair collar.
    _,pair=cKDTree(v).query(v*[-1,1,1]);active[pair[active]]=True;active&=~stock
    ix=np.flatnonzero(active);best=p.copy();bestcount=start;initial=p.copy();history=[]
    for step in range(50):
        p[ix]=.8*p[ix]+.2*(avg@p)[ix]
        mirror=np.einsum('ni,nij->nj',mirror_bary,p[t[mirror_face]])*[-1,1,1]
        p[estids]=.5*(p[estids]+mirror)
        p[centre_ids,0]=scale*v[centre_ids,0]
        constrained=np.union1d(np.flatnonzero(estimate&(slots=='legs')),centre_ids)
        other=np.union1d(np.setdiff1d(ix,constrained),np.flatnonzero(estimate&(slots=='top')))
        if len(other):p[other],_,_,_=h.bind(p[other],vp,vt,vf['group'],slots[other])
        p[constrained],_,_=plane_bind(p[constrained],vp,vt,vf['group'])
        if step%10==9:
            bad=defects(p,t,vf,slots[t[:,0]]);count=int(bad.sum());history.append([step+1,count]);print('Pinned/symmetric join repair',step+1,count,flush=True)
            if count<bestcount:best=p.copy();bestcount=count
            if count==0:break
            if step>=19 and count>bestcount:break
    return best,dict(initialFlags=start,remainingFlags=bestcount,history=history,movementMm=h.stats(np.linalg.norm(best-initial,axis=1)))

def untangle_local(p,v,t,vf,slots,stock,centre_ids,scale):
    """Search paired tangent moves for the few remaining free-vertex folds."""
    p=p.copy();vp=vf['position'];vt=vf['triangles'];groups=vf['group'];changes=[]
    pairdist,pair=cKDTree(v).query(v*[-1,1,1]);centre=set(centre_ids.tolist())
    vn=np.cross(vp[vt[:,1]]-vp[vt[:,0]],vp[vt[:,2]]-vp[vt[:,0]])
    radii=np.repeat([.05,.1,.2,.4,.8,1.6,3.2],24);angle=np.tile(np.arange(24)*2*np.pi/24,7)
    for iteration in range(3):
        bad=defects(p,t,vf,slots[t[:,0]]);count=int(bad.sum())
        if not count:break
        changed=False
        for i in np.unique(t[bad]):
            if stock[i]:continue
            j=int(pair[i]);paired=(j!=i)&(pairdist[i]<1e-3)&(~stock[j])
            vv=[int(i),j] if paired else [int(i)]
            local=np.flatnonzero(np.isin(t,vv).any(1));_,ff,_,_=h.bind(p[[i]],vp,vt,groups,slots[[i]])
            n=vn[ff[0]];n=n/np.linalg.norm(n);axis=np.eye(3)[np.argmin(abs(n))];e1=np.cross(n,axis);e1/=np.linalg.norm(e1);e2=np.cross(n,e1)
            q=p[i]+radii[:,None]*(np.cos(angle)[:,None]*e1+np.sin(angle)[:,None]*e2)
            if i in centre:q[:,0]=scale*v[i,0];q,_,_=plane_bind(q,vp,vt,groups)
            else:q,_,_,_=h.bind(q,vp,vt,groups,np.full(len(q),slots[i]))
            if paired:
                qj=q*[-1,1,1]
                if j in centre:qj[:,0]=scale*v[j,0];qj,_,_=plane_bind(qj,vp,vt,groups)
                else:qj,_,_,_=h.bind(qj,vp,vt,groups,np.full(len(qj),slots[j]))
            tri=np.broadcast_to(p[t[local]],(len(q),len(local),3,3)).copy()
            for k in range(3):
                mask=t[local,k]==i;tri[:,mask,k]=q[:,None,:]
                if paired:mask=t[local,k]==j;tri[:,mask,k]=qj[:,None,:]
            _,f,_,_=h.bind(tri.mean(2).reshape(-1,3),vp,vt,groups,np.tile(slots[t[local,0]],len(q)))
            n=np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0]);negative=(np.sum(n*vn[f].reshape(len(q),len(local),3),axis=2)<-1e-8)|(np.linalg.norm(n,axis=2)<1e-9)
            counts=negative.sum(1);movement=np.linalg.norm(q-p[i],axis=1)
            rank=np.lexsort((movement,counts))
            for k in rank[:3]:
                trial=p.copy();trial[i]=q[k]
                if paired:trial[j]=qj[k]
                number=int(defects(trial,t,vf,slots[t[:,0]]).sum())
                if number<count:
                    changes.append(dict(vertices=vv,movementMm=float(movement[k]),flagsBefore=count,flagsAfter=number));p=trial;count=number;changed=True;break
            if not count:break
        if not changed:break
    print('Local tangent untangle',changes,flush=True)
    return p,changes

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    a=np.load(PRIOR/'mapping.npz');af=np.load(h.AF);vf=np.load(h.VF);v=a['afPosition'];t=a['triangles'];old=a['mappedPosition'];mode=a['mode'];donor=a['donor']
    protected=[h.AF,h.VF,PRIOR/'mapping.npz',PRIOR/'accuracy-comparison.npz']+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'))
    hashes={str(p):h.sha(p) for p in protected}
    flat,vu,valid=h.native_material_surface(vf);vp=vf['position'];vt=vf['triangles']
    valid&=vf['originalWorkingFace']>=0
    area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)
    face=np.zeros(len(v),int);corner=np.zeros(len(v),int)
    for f in np.argsort(area):face[t[f]]=f;corner[t[f]]=np.arange(3)
    uv=af['uv'][face,corner];slots=af['group'][face];donor=donor.copy()
    # A newly rebuilt patch is not a native UV witness merely because its
    # inherited material label says skin. Retained native skin stays pinned.
    generated=(vf['originalWorkingFace'][a['vanillaFace']]<0)&(donor>=0)&(donor<2)
    donor[generated]=-1;verified=np.zeros(len(v),bool)
    for slot,key in [('top',0),('legs',1)]:
        fs=np.flatnonzero((vf['group']==slot+'_skin')&valid);ids=np.flatnonzero(slots==slot)
        ff,bb=h.addresses(vu[fs],uv[ids]);ok=ff>=0
        donor[ids[ok]]=key;verified[ids[ok]]=True
    unverified=(donor>=0)&(donor<2)&~verified
    donor[unverified]=-1
    low=np.full((len(v),2),np.inf);high=np.full((len(v),2),-np.inf)
    for k in range(3):np.minimum.at(low,t[:,k],af['uv'][:,k]);np.maximum.at(high,t[:,k],af['uv'][:,k])
    # A welded vertex may have genuinely different material addresses on its
    # incident charts. Choosing the largest face must not make one arbitrary
    # chart a hard geometric anchor. Both charts' interior evidence is fitted.
    seam=np.linalg.norm(high-low,axis=1)>.02
    seam_reclassified=seam&(donor>=0)&(donor<2)
    donor[seam_reclassified]=-1
    stock=(donor>=0)&(donor<2);covered=donor>=0
    crotch=(abs(v[:,0])<65)&(v[:,1]>800)&(v[:,1]<955)
    mode=np.where(covered,0,np.where(crotch,2,1))
    p=a['preJoinRepairPosition'].copy();raw=np.zeros_like(v);bias_report={};data=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz')
    for i,key in enumerate(KEYS):
        if i<2:continue
        slot='legs' if 'legs' in key else 'top';base='stock_legs' if slot=='legs' else 'stock_top'
        corrected,info=donor_bias(data[key+'_uv'],data[key+'_p'],data[base+'_uv'],data[base+'_p']);bias_report[key]=info
        ids=np.flatnonzero(donor==i)
        if len(ids):
            q,ok=h.locate(data[key+'_uv'],uv[ids],corrected);assert ok.all();raw[ids]=q
        print('Donor bias',key,info,flush=True)
    outfit=np.flatnonzero(donor>=2)
    p[outfit],_,_,_=h.bind(raw[outfit],vp,vt,vf['group'],slots[outfit],flat)
    # Direct stock addresses are retained exactly; no blanket join smoothing.
    avg,_=graph(v,t);L=diags(np.ones(len(v)))-avg;missing=np.flatnonzero(~covered);fixed=np.flatnonzero(covered)
    oldgrid=a['oldMappedPosition'];delta=np.zeros_like(v);delta[fixed]=p[fixed]-oldgrid[fixed]
    delta[missing]=spsolve(L[missing][:,missing].tocsc(),-L[missing][:,fixed]@delta[fixed]);p[missing]=oldgrid[missing]+delta[missing]
    p[missing],_,_,_=h.bind(p[missing],vp,vt,vf['group'],slots[missing])
    # Covered triangle interiors also constrain adjacent uncovered vertices.
    # Per-vertex-only lookup lost these observations at the footprint edge.
    centre_uv=af['uv'].mean(1);witness=np.zeros(len(t),bool);references=np.zeros((len(t),3))
    for slot in ['top','legs']:
        fs=np.flatnonzero((vf['group']==slot+'_skin')&valid);ids=np.flatnonzero(af['group']==slot)
        q,ok=h.locate(vu[fs],centre_uv[ids],vp[vt[fs]])
        witness[ids[ok]]=True;references[ids[ok]]=q[ok]
    adjustable=~stock;unknown=np.flatnonzero(adjustable)
    touching=np.flatnonzero(witness&(adjustable[t]).any(1));remap=np.full(len(v),-1);remap[unknown]=np.arange(len(unknown))
    rows=[];cols=[];values=[];rhs=references[touching].copy()
    for j in range(3):
        vv=t[touching,j];free=adjustable[vv]
        rows.extend(np.flatnonzero(free));cols.extend(remap[vv[free]]);values.extend(np.full(int(free.sum()),1/3))
        rhs[~free]-=p[vv[~free]]/3
    B=coo_matrix((values,(rows,cols)),shape=(len(touching),len(unknown))).tocsr()
    if len(touching):
        Q=diags(np.ones(len(unknown)))+100*(B.T@B)
        q=spsolve(Q.tocsc(),p[unknown]+100*(B.T@rhs))
        p[unknown],_,_,_=h.bind(q,vp,vt,vf['group'],slots[unknown])
    print('Rebuilt native UV vertices excluded',int(generated.sum()),'interior seam constraints',len(touching),flush=True)
    before_symmetry=p.copy()
    # Fit a single canonical half-space field. Evaluating at +/-X uses the
    # same data/function, rather than assuming the AF topology has mirror IDs.
    estimate=mode!=0;support=estimate.copy()
    for _ in range(2):support|=(avg@support.astype(float))>0
    canonical=v[support].copy();canonical[:,0]=abs(canonical[:,0])
    values=p[support].copy();values[:,0]*=np.where(v[support,0]<0,-1,1)
    domain,inv=np.unique(canonical.round(4),axis=0,return_inverse=True)
    mean=np.zeros((len(domain),3));np.add.at(mean,inv,values);mean/=np.bincount(inv)[:,None]
    field=RBFInterpolator(domain,mean-domain,neighbors=min(48,len(domain)),smoothing=1e-4)
    q=v[estimate].copy();q[:,0]=abs(q[:,0]);symmetric=q+field(q);symmetric[:,0]*=np.where(v[estimate,0]<0,-1,1)
    p[estimate]=symmetric
    _,_,_,centre_faces=centre_trace(v,t,p,mode);centre_ids=np.unique(t[centre_faces])
    # A common X scale on every vertex incident on the centre cut makes the
    # ENTIRE piecewise-linear X=0 trace centred, not just selected vertices.
    anchors=(abs(v[:,0])>5)&(abs(v[:,0])<35)&(v[:,1]>840)&(v[:,1]<970)&stock
    centre_pins=centre_ids[stock[centre_ids]&(abs(v[centre_ids,0])>1)]
    scale=float(np.median(p[centre_pins,0]/v[centre_pins,0])) if len(centre_pins) else float(np.median(p[anchors,0]/v[anchors,0]))
    p[centre_ids,0]=scale*v[centre_ids,0]
    constrain=np.union1d(np.flatnonzero(estimate&(slots=='legs')),centre_ids)
    p[constrain],_,_=plane_bind(p[constrain],vp,vt,vf['group'])
    upper_estimate=np.flatnonzero(estimate&(slots=='top'))
    p[upper_estimate],_,_,_=h.bind(p[upper_estimate],vp,vt,vf['group'],slots[upper_estimate])
    estids=np.flatnonzero(estimate);mirrored=v[estids]*[-1,1,1]
    _,mf,mb,_=h.bind(mirrored,v,t,af['group'],slots[estids])
    before_quality=p.copy()
    p,repair_report=repair_free_joins(p,v,t,vf,slots,stock,estimate,centre_ids,scale,avg,mf,mb)
    p,local_repairs=untangle_local(p,v,t,vf,slots,stock,centre_ids,scale)
    final,f,b,_=h.bind(p,vp,vt,vf['group'],slots)
    assert np.max(np.linalg.norm(final-p,axis=1))<1e-7
    bad=defects(p,t,vf,af['group']);source,trace,traceface,_=centre_trace(v,t,p,mode)
    _,trace_old,_,_=centre_trace(v,t,old,mode)
    # Mirrored evaluation samples account for unpaired central topology.
    reflected=np.einsum('ni,nij->nj',mb,p[t[mf]])*[-1,1,1]
    sym_error=np.linalg.norm(reflected-p[estids],axis=1)
    centre_stock=centre_ids[stock[centre_ids]];stock_other=stock.copy();stock_other[centre_ids]=False
    comparison=np.load(PRIOR/'accuracy-comparison.npz');faces=comparison['afFace'];ref=comparison['reference']
    error=np.linalg.norm(p[t[faces]].mean(1)-ref,axis=1);pre_error=np.linalg.norm(a['preJoinRepairPosition'][t[faces]].mean(1)-ref,axis=1)
    reliable=witness[faces]
    reliable_comparison=dict(previous=h.stats(comparison['hybridErrorMm'][reliable]),revised=h.stats(error[reliable]),excludedRebuiltUvSamples=int((~reliable).sum()),scope='Identical retained native skin UV witnesses, excluding rebuilt patch UVs. Correspondence consistency, not independent anatomy truth.')
    with (OUT/'OutlierSamples.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['AF_face','previous_mm','revised_mm','retained_native_UV_reference'])
        writer.writerows(zip(faces,comparison['hybridErrorMm'],error,reliable.astype(int)))
    order=np.argsort(comparison['hybridErrorMm'])[::-1];rows=[]
    for at in order[:40]:
        ff=int(faces[at]);idx=t[ff];rows.append(dict(face=ff,source=v[idx].mean(0).tolist(),previousErrorMm=float(comparison['hybridErrorMm'][at]),beforeV1RelaxationErrorMm=float(pre_error[at]),revisedErrorMm=float(error[at]),donors=[KEYS[d] if d>=0 else 'estimated' for d in donor[idx]],v1Relaxed=a['joinRelaxedVertex'][idx].tolist()))
    new_outliers=[]
    ranked=np.argsort(np.where(reliable,error,-1))[::-1][:20]
    for at in ranked:
        ff=int(faces[at]);idx=t[ff];slot=af['group'][ff];fs=np.flatnonzero((vf['group']==slot+'_skin')&valid)
        exact,found=h.locate(vu[fs],af['uv'][ff],vp[vt[fs]])
        mismatch=np.linalg.norm(uv[idx]-af['uv'][ff],axis=1)
        floor=float(np.linalg.norm(exact.mean(0)-ref[at])) if found.all() else None
        new_outliers.append(dict(face=ff,distanceMm=float(error[at]),sourceCentreMm=v[idx].mean(0).tolist(),methods=mode[idx].tolist(),availableNativeCornerSamples=int(found.sum()),exactCornerInterpolationErrorMm=floor,vertexUvChartMismatch=float(mismatch.max())))
    flagged=18201;idx=t[flagged];tri=old[idx];n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);long=max(np.linalg.norm(tri[i]-tri[j]) for i,j in [(0,1),(1,2),(2,0)])
    report=dict(status='Diagnostic symmetry/bias-correction candidate; accepted assets unchanged',inputHashes=hashes,
        causes=dict(donorJoins='Same-UV outfit geometry differs from stock. Hard priority mixed shifted donor vertices with native stock vertices.',v1Relaxation='Unconstrained collar relaxation moved native stock UV anchors; armpit error grew from 0.40 mm to 7.08 mm.',centreDrift='Unconstrained harmonic displacement and nearest-surface projection did not fix the symmetry plane.',innerThigh='At face 18201, one stock anchor and two inferred vertices nearly aligned, then crossed the local surface orientation.'),
        flaggedFace=dict(face=flagged,vertices=idx.tolist(),v1AreaMm2=float(np.linalg.norm(n)/2),v1MinimumAltitudeMm=float(np.linalg.norm(n)/long),revisedFlagged=bool(bad[flagged])),
        generatedSkinUvVerticesReclassified=int(generated.sum()),unverifiedStockFallbackVerticesReclassified=int(unverified.sum()),multiChartNativeVerticesReclassified=int(seam_reclassified.sum()),interiorSeamConstraints=len(touching),donorBiasCorrections=bias_report,pinnedSymmetricJoinRepair=repair_report,localTangentRepairs=local_repairs,largestPreviousOutliers=rows,largestRemainingReliableOutliers=new_outliers,reliableComparison=reliable_comparison,comparison=dict(previous=h.stats(comparison['hybridErrorMm']),revised=h.stats(error),scope='Same historical comparison cohort; rebuilt cleavage UV witnesses are now recognized as estimated. Not independent anatomical accuracy.'),
        estimatedSymmetryMm=h.stats(sym_error),crotchEstimatedSymmetryMm=h.stats(sym_error[mode[estids]==2]),centre=dict(scale=scale,incidentVertices=len(centre_ids),stockVerticesRequiringCentreConstraint=centre_stock.tolist(),v1TraceDriftMm=h.stats(abs(trace_old[:,0])),revisedTraceDriftMm=h.stats(abs(trace[:,0])),sampleCount=len(trace)),
        stockOutsideCentreMovementMm=h.stats(np.linalg.norm(p[stock_other]-a['preJoinRepairPosition'][stock_other],axis=1)),stockCentreMovementMm=h.stats(np.linalg.norm(p[centre_stock]-a['preJoinRepairPosition'][centre_stock],axis=1)),
        remainingFlagFaces=np.flatnonzero(bad).tolist(),remainingFlagCount=int(bad.sum()),
        limits='Canonical symmetric field is bound back onto the original slightly asymmetric 4x surface. Final reflected geometry can differ through target asymmetry and finite tessellation; centre X is constrained independently. No complete self-intersection certification.')
    assert abs(trace[:,0]).max()<1e-8
    assert np.linalg.norm(p[stock_other]-a['preJoinRepairPosition'][stock_other],axis=1).max()<1e-8
    assert all(h.sha(path)==value for path,value in hashes.items())
    np.savez_compressed(OUT/'mapping.npz',**{k:a[k] for k in a.files if k not in ['mappedPosition','vanillaFace','vanillaBary','donor','mode']},mappedPosition=p,vanillaFace=f,vanillaBary=b,donor=donor,mode=mode,centreConstrainedVertex=centre_ids,beforeSymmetryPosition=before_symmetry,beforeQualityPosition=before_quality)
    np.savez_compressed(OUT/'diagnostics.npz',afFace=faces,reference=ref,reliableNativeUv=reliable,previousErrorMm=comparison['hybridErrorMm'],revisedErrorMm=error,centreSource=source,centrePrevious=trace_old,centreRevised=trace,centreAfFace=traceface,reflectedEstimateErrorMm=sym_error)
    write_obj(OUT/'AF-on-Vanilla-hybrid.obj',p,t,h.safe_normals(p,t)[t],af['uv'],af['group'])
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['flaggedFace','comparison','centre','stockOutsideCentreMovementMm','estimatedSymmetryMm','remainingFlagFaces']},indent=2),flush=True)
    h.OUT=OUT;h.render(af,vf,p,old,a['testGrid'],mode);h.chest_review(af,vf,p,old)
    render_diagnostics(a,p,report,source,trace_old,trace)

def render_diagnostics(a,p,report,source,old_trace,new_trace):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    im=Image.new('RGB',(1300,620),'#18202a');d=ImageDraw.Draw(im)
    d.text((30,15),'Crotch centre trace / exact AF X=0 surface intersections',font=font,fill='white')
    for row,(label,trace) in enumerate([('Previous mapping',old_trace),('Symmetry + centre constraint',new_trace)]):
        y=65+row*245;d.text((30,y),label,font=font,fill='white')
        for x in [-1.5,-1,-.5,0,.5,1,1.5]:
            px=650+x*350;d.line((px,y+35,px,y+205),fill='#354552');d.text((px-20,y+205),str(x),font=font,fill='white')
        for i in range(len(trace)):
            px=650+trace[i,0]*350;py=y+40+(source[i,2]+110)/220*155
            d.ellipse((px-2,py-2,px+2,py+2),fill='#ffbd75' if row==0 else '#79e7bd')
    d.text((30,570),'Horizontal axis: lateral displacement in mm. Vertical extent: front-to-rear positions.',font=font,fill='white')
    im.save(OUT/'centreline-check.png')

if __name__=='__main__':run()
