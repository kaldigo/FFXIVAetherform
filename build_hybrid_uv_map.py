"""Isolated shared-skin-UV / local inherited-grid mapping experiment.

AF -> cleaned vanilla; never writes accepted inputs. The historic polygon atlas
is evaluated directly, rather than approximating the old method with an RBF.
Native outfit positions are witnesses for binding UV addresses onto vanilla,
not replacements for the accepted vanilla shape. Hidden anatomy is estimated.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra
from PIL import Image,ImageDraw,ImageFont
from compare_af_bases import closest_surface
from clean_reference import normals,graph
from reference_surface import write_obj
from surface_diagnostics import raster
from transfer_landmarks import read_points
from compare_vanilla_bibo_uv import unfold
from reference_surface import load_snapshot,field

OUT=Path('outputs/hybrid-uv-map-v1')
AF=Path('outputs/af-rear-cleft-v3/af-fitting-reference.npz')
VF=Path('outputs/bra-postprocess-v5/body-fit-reference.npz')
HIST=Path('../.work/flap-free-atlas-full-body-20261121/body-map')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(a):
    a=np.asarray(a);return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else dict(count=0)

def locate(uv,q,values):
    f,b=addresses(uv,q);good=f>=0;result=np.zeros((len(q),values.shape[-1]))
    result[good]=np.einsum('ni,nij->nj',b[good],values[f[good]])
    return result,good

def addresses(uv,q):
    """Exact triangle lookup accelerated by conservative UV bounding bins."""
    a,b=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0];det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    low=np.floor(uv.min(1)*128).astype(int);high=np.floor(uv.max(1)*128).astype(int)
    bins={}
    for f in np.flatnonzero(abs(det)>1e-13):
        for x in range(max(-1,low[f,0]),min(129,high[f,0])+1):
            for y in range(max(-1,low[f,1]),min(129,high[f,1])+1):bins.setdefault((x,y),[]).append(f)
    face=np.full(len(q),-1,int);bary=np.zeros((len(q),3))
    for i,point in enumerate(q):
        ids=np.array(bins.get(tuple(np.floor(point*128).astype(int)),[]),int)
        if not len(ids):continue
        d=point-uv[ids,0]
        u=(d[:,0]*b[ids,1]-d[:,1]*b[ids,0])/det[ids];v=(a[ids,0]*d[:,1]-a[ids,1]*d[:,0])/det[ids]
        bc=np.c_[1-u-v,u,v];valid=bc.min(1)>=-1e-7
        if not valid.any():continue
        j=np.flatnonzero(valid)[np.argmax(bc[valid].min(1))];face[i]=ids[j];bary[i]=np.maximum(bc[j],0);bary[i]/=bary[i].sum()
    return face,bary

def old_map(face,bary):
    """Invert saved common polygon pieces using AF face/barycentric addresses."""
    cache=OUT/'historic-evaluation.npz'
    if cache.exists():
        c=np.load(cache)
        if np.array_equal(face,c['face']) and np.array_equal(bary,c['bary']):return c['point'],c['found']
    print('Evaluating original polygon atlas',flush=True)
    m=np.load(HIST/'VanillaToAF.polymap.npz');aface=m['afFace'];ab=m['afBary'];sb=m['sourceBary'];sf=m['sourceFace']
    source=np.load(HIST/'combined.npz')['source_position']
    order=np.argsort(aface,kind='stable');sortedface=aface[order]
    result=np.zeros((len(face),3));found=np.zeros(len(face),bool)
    for f in np.unique(face):
        ix=np.flatnonzero(face==f);lo,hi=np.searchsorted(sortedface,[f,f+1]);ii=order[lo:hi]
        if not len(ii):continue
        a=ab[ii,1,:2]-ab[ii,0,:2];b=ab[ii,2,:2]-ab[ii,0,:2];det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
        for j in ix:
            d=bary[j,:2]-ab[ii,0,:2];safe=np.where(abs(det)>1e-18,det,1)
            u=(d[:,0]*b[:,1]-d[:,1]*b[:,0])/safe;v=(a[:,0]*d[:,1]-a[:,1]*d[:,0])/safe
            bc=np.c_[1-u-v,u,v];valid=(abs(det)>1e-18)&(bc.min(1)>-2e-6)
            if not valid.any():continue
            k=np.flatnonzero(valid)[np.argmax(bc[valid].min(1))];w=np.clip(bc[k],0,1);w/=w.sum()
            result[j]=(w@sb[ii[k]])@source[sf[ii[k]]];found[j]=True
    np.savez_compressed(cache,face=face,bary=bary,point=result,found=found)
    return result,found

def bind(points,v,t,groups,slots,flat=None):
    """Exact nearest triangle within the corresponding top/legs component."""
    p=np.zeros_like(points);face=np.zeros(len(points),int);bary=np.zeros_like(points);dist=np.zeros(len(points))
    for slot in ['top','legs']:
        ids=np.flatnonzero(slots==slot);fs=np.flatnonzero(np.char.startswith(groups,slot))
        if not len(ids):continue
        d,f,b=closest_surface(points[ids],v[t[fs]] if flat is None else flat[fs])
        face[ids]=fs[f];bary[ids]=b;dist[ids]=d;p[ids]=np.einsum('ni,nij->nj',b,v[t[fs[f]]])
    return p,face,bary,dist

def native_material_surface(vf):
    """Carry native skin UVs and flat geometry through saved surface lineage."""
    working=np.load('outputs/working-body-4x/body-fit-reference.npz')
    native=np.load('outputs/vanilla-reference-v1/vanilla-reference.npz')
    wf=np.einsum('fci,fcij->fcj',working['cornerNativeBary'],native['sourcePosition'][working['cornerNativeFace']])
    flat=np.einsum('fci,fcij->fcj',vf['sourceWorkingBary'],wf[vf['sourceWorkingFace']])
    identities=native['sourceIdentity'];nu=np.zeros((len(identities),3,2))
    for slot,file in [('top','stock-top.json'),('legs','stock-dwn.json')]:
        s,data,meshes=load_snapshot(Path('../.work/uv-stock-lines-20261119/decoded')/file)
        for mid in [0,1]:
            m=next(m for m in meshes if m['id']==mid);nt=np.frombuffer(data,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
            select=(identities[:,0]==slot)&(identities[:,1]==str(mid));nu[select]=field(data,m,4)[nt,:2][identities[select,2].astype(int)//3]
    nu=unfold(nu,native['sourcePosition'])
    wu=np.einsum('fci,fcij->fcj',working['cornerNativeBary'],nu[working['cornerNativeFace']])
    current_uv=np.einsum('fci,fcij->fcj',vf['sourceWorkingBary'],wu[vf['sourceWorkingFace']])
    valid_work=(identities[working['cornerNativeFace'],1]=='0').all(1)
    valid_current=valid_work[vf['sourceWorkingFace']].all(1)&(np.ptp(current_uv,axis=1).max(1)<.2)
    return flat,current_uv,valid_current

def relax_joins(p,t,v,vt,groups,slots):
    """Small surface-constrained collar repair; never edits input surfaces."""
    p=p.copy();avg,_=graph(p+np.arange(len(p))[:,None]*1e-12,t)
    # Uniform adjacency avoids infinite weights at collapsed mapped edges.
    avg.data[:]=1;avg=diags(1/np.asarray(avg.sum(1)).ravel())@avg
    vn=np.cross(v[vt[:,1]]-v[vt[:,0]],v[vt[:,2]]-v[vt[:,0]])
    def defects(q):
        _,face,_,_=bind(q[t].mean(1),v,vt,groups,slots[t[:,0]])
        n=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
        return (np.linalg.norm(n,axis=1)<1e-8)|(np.sum(n*vn[face],axis=1)<-1e-8)
    bad=defects(p);start=int(bad.sum());active=np.zeros(len(p),bool);active[np.unique(t[bad])]=True
    for _ in range(2):active|=(avg@active.astype(float))>0
    ix=np.flatnonzero(active);initial=p.copy()
    print('Local surface join relaxation',start,'faces',len(ix),'vertices',flush=True)
    best=p.copy();score=start
    for iteration in range(30):
        q=.6*p[ix]+.4*(avg@p)[ix]
        p[ix],_,_,_=bind(q,v,vt,groups,slots[ix])
        if iteration%5==4:
            count=int(defects(p).sum())
            if count<score:best=p.copy();score=count
            if count==0:break
    return best,dict(initialDefectFaces=start,remainingDefectFaces=score,affectedVertices=len(ix),movementMm=stats(np.linalg.norm(best[ix]-initial[ix],axis=1)))

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[AF,VF,Path('outputs/af-rear-cleft-v3/AF-Fitting.points.json'),Path('outputs/bra-postprocess-v5/Vanilla-BodyFit.points.json'),
        Path('outputs/working-body-4x/body-fit-reference.npz'),Path('outputs/vanilla-reference-v1/vanilla-reference.npz'),
        Path('outputs/summer-uv-review/requested-donor-uv-arrays.npz'),HIST/'VanillaToAF.polymap.npz',HIST/'combined.npz']
    protected+=list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'))
    before={str(p):sha(p) for p in protected}
    af=np.load(AF);vf=np.load(VF);v=af['position'];t=af['triangles'];vp=vf['position'];vt=vf['triangles']
    flat,current_uv,valid_current=native_material_surface(vf)
    # One largest-area incident face supplies each native vertex's material
    # address. Keep all original per-corner UVs on the diagnostic OBJ.
    area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)
    face=np.zeros(len(v),int);corner=np.zeros(len(v),int)
    for f in np.argsort(area):face[t[f]]=f;corner[t[f]]=np.arange(3)
    bary=np.eye(3)[corner];uv=af['uv'][face,corner];slots=af['group'][face]
    old_raw,old_found=old_map(face,bary)
    # The historic atlas omits two buried genital vertices. Explicitly fill
    # those two from neighbours; exclude them from historical accuracy claims.
    if not old_found.all():
        average,_=graph(v,t);lap=diags(np.ones(len(v)))-average
        miss=np.flatnonzero(~old_found);have=np.flatnonzero(old_found)
        delta=old_raw-v
        delta[miss]=spsolve(lap[miss][:,miss].tocsc(),-lap[miss][:,have]@delta[have])
        old_raw[miss]=v[miss]+delta[miss]
    print('Binding original mapping to current cleaned vanilla',flush=True)
    old,old_f,old_b,old_d=bind(old_raw,vp,vt,vf['group'],slots,flat)
    donors=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz')
    priority=['stock_top','stock_legs','lunar_top','lunar_legs','sunset','socialite_top','socialite_legs','viera_top','viera_legs']
    raw=np.zeros_like(v);owner=np.full(len(v),-1,int)
    for i,key in enumerate(priority):
        slot='legs' if 'legs' in key else 'top';ids=np.flatnonzero((owner<0)&(slots==slot))
        if not len(ids):continue
        p,good=locate(donors[key+'_uv'],uv[ids],donors[key+'_p']);raw[ids[good]]=p[good];owner[ids[good]]=i
        print(key,int(good.sum()),flush=True)
    covered=owner>=0;target=np.zeros_like(v);donor_d=np.zeros(len(v));target_f=np.full(len(v),-1);target_b=np.zeros_like(v)
    target[covered],target_f[covered],target_b[covered],donor_d[covered]=bind(raw[covered],vp,vt,vf['group'],slots[covered],flat)
    # Where the cleaned mesh retains native skin UVs, bind directly in UV
    # space: no geometric projection or garment-dependent witness needed.
    # Never unfold UVs AFTER remesh interpolation: interpolation may cross
    # a repeated-U tile or a skin/cloth chart. Unfold native corners first,
    # then carry only native skin witnesses through the saved lineage.
    for slot in ['top','legs']:
        fs=np.flatnonzero((vf['group']==slot+'_skin')&valid_current);ids=np.flatnonzero(slots==slot)
        owners,bs=addresses(current_uv[fs],uv[ids]);good=owners>=0
        for row in np.flatnonzero(good):
            ownerface=owners[row];b=bs[row]
            j=ids[row];target[j]=b@vp[vt[fs[ownerface]]];target_f[j]=fs[ownerface];target_b[j]=b
            owner[j]=0 if slot=='top' else 1;donor_d[j]=0
        print('Direct current skin',slot,int(good.sum()),flush=True)
    covered=owner>=0
    # Use the actual historic local grid only for the substantial unobserved
    # crotch patch, with a smooth correction constrained by all UV rim nodes.
    # This is a derivative of the old grid, not a new global registration.
    avg,metric=graph(v,t);L=diags(np.ones(len(v)))-avg
    missing=np.flatnonzero(~covered);fixed=np.flatnonzero(covered)
    correction=np.zeros_like(v);correction[fixed]=target[fixed]-old[fixed]
    correction[missing]=spsolve(L[missing][:,missing].tocsc(),-L[missing][:,fixed]@correction[fixed])
    mapped=old+correction
    mapped[missing],target_f[missing],target_b[missing],_=bind(mapped[missing],vp,vt,vf['group'],slots[missing])
    pre_relax=mapped.copy()
    mapped,join_repair=relax_joins(mapped,t,vp,vt,vf['group'],slots)
    moved=np.linalg.norm(mapped-pre_relax,axis=1)>1e-9
    if moved.any():mapped[moved],target_f[moved],target_b[moved],_=bind(mapped[moved],vp,vt,vf['group'],slots[moved])
    crotch=(abs(v[:,0])<65)&(v[:,1]>800)&(v[:,1]<955)
    mode=np.where(covered,0,np.where(crotch,2,1))
    # Spatial test grid originates on AF and is carried by correspondence,
    # so gaps and joins cannot disappear behind an atlas texture seam.
    grid=np.c_[v[:,0]/20,v[:,1]/20,v[:,2]/20]
    np.savez_compressed(OUT/'mapping.npz',afPosition=v,triangles=t,afUv=af['uv'],mappedPosition=mapped,
        vanillaFace=target_f,vanillaBary=target_b,mode=mode,donor=owner,oldMappedPosition=old,
        inheritedGridCorrection=correction,testGrid=grid,preJoinRepairPosition=pre_relax,joinRelaxedVertex=moved)
    write_obj(OUT/'AF-on-Vanilla-hybrid.obj',mapped,t,safe_normals(mapped,t)[t],af['uv'],af['group'])
    # Verify serialization addresses and input immutability.
    replay=np.einsum('ni,nij->nj',target_b,vp[vt[target_f]])
    assert np.max(np.linalg.norm(replay-mapped,axis=1))<1e-8
    assert all(sha(p)==h for p,h in before.items())
    # Correspondence comparison uses actual saved old pairs on native skin.
    # Equal UV addresses are the reference, not independent anatomical truth.
    diag=np.load('outputs/vanilla-bibo-uv-review/uv-landmark-diagnostics.npz')
    names,pf,pb=read_points('outputs/af-rear-cleft-v3/AF-Fitting.points.json')
    q=diag['vanillaUnfoldedUv'];expected,ok=locate(af['uv'],q,v[t]);oldpoint=np.einsum('ni,nij->nj',pb,v[t[pf]])
    eligible=diag['nativeSkin']&ok
    discrepancy=np.linalg.norm(expected[eligible]-oldpoint[eligible],axis=1)
    # Isolate gross chart/side mismatches in the report rather than hide them.
    rows=[dict(name=names[i],distanceMm=float(np.linalg.norm(expected[i]-oldpoint[i])),uv=q[i].tolist()) for i in np.flatnonzero(eligible)]
    rows.sort(key=lambda x:x['distanceMm'],reverse=True)
    # Identical triangle-centre samples for both fitted candidates, evaluated
    # against the retained native skin UV surface. This also measures the
    # finite AF tessellation/interpolation error of the new mapping.
    cu=af['uv'].mean(1);reference=np.zeros((len(t),3));witness=np.zeros(len(t),bool)
    for slot in ['top','legs']:
        fs=np.flatnonzero((vf['group']==slot+'_skin')&valid_current);ids=np.flatnonzero(af['group']==slot)
        q,ok=locate(current_uv[fs],cu[ids],vp[vt[fs]])
        reference[ids[ok]]=q[ok];witness[ids[ok]]=True
    old_error=np.linalg.norm(old[t].mean(1)-reference,axis=1)
    new_error=np.linalg.norm(mapped[t].mean(1)-reference,axis=1)
    comparison=dict(reference='Same shared-UV locations on retained native skin, sampled at identical AF triangle centres; UV-defined correspondence consistency, not independent anatomy truth',
        overall=dict(previous=stats(old_error[witness]),hybrid=stats(new_error[witness])),
        parts={slot:dict(previous=stats(old_error[witness&(af['group']==slot)]),hybrid=stats(new_error[witness&(af['group']==slot)])) for slot in ['top','legs']})
    np.savez_compressed(OUT/'accuracy-comparison.npz',afFace=np.flatnonzero(witness),reference=reference[witness],previousErrorMm=old_error[witness],hybridErrorMm=new_error[witness])
    # Join checks: movement along edges entering an inferred patch, compared
    # with the original map on identical edges. Finite values are diagnostic,
    # not certification against folding.
    edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    join=edges[covered[edges[:,0]]!=covered[edges[:,1]]]
    def lengths(p,e):return np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1)
    dest_normal=np.cross(mapped[t[:,1]]-mapped[t[:,0]],mapped[t[:,2]]-mapped[t[:,0]])
    # Compare against vanilla geometric normals at the nearest surface of
    # triangle centres; body orientation changes alone are not inversions.
    _,nf,_,_=bind(mapped[t].mean(1),vp,vt,vf['group'],af['group'])
    vn=np.cross(vp[vt[:,1]]-vp[vt[:,0]],vp[vt[:,2]]-vp[vt[:,0]])
    reversed_faces=np.sum(dest_normal*vn[nf],axis=1)<-1e-8
    collapsed=np.linalg.norm(dest_normal,axis=1)<1e-9
    report=dict(status='Diagnostic candidate; not accepted or installed',direction='AF to cleaned vanilla',collapsedTriangles=int(collapsed.sum()),
        inputHashes=before,vertices=len(v),joinRepair=join_repair,historicAtlasMissingVertices=np.flatnonzero(~old_found).tolist(),coveredVertices=int(covered.sum()),smallGapVertices=int((mode==1).sum()),localCrotchGridVertices=int((mode==2).sum()),
        donors={k:int((owner==i).sum()) for i,k in enumerate(priority)},donorProjectionMm=stats(donor_d[covered]),
        oldMapProjectionMm=stats(old_d),localGridBoundaryCorrectionMm=stats(np.linalg.norm(correction[missing],axis=1)),
        joinEdges=len(join),joinEdgeLengthMm=dict(hybrid=stats(lengths(mapped,join)),previous=stats(lengths(old,join))),
        opposedToNearestVanillaFace=int(reversed_faces.sum()),opposedFaceIndices=np.flatnonzero(reversed_faces).tolist(),
        matchedSampleComparison=comparison,previousPairDisagreementWithSharedUvMm=stats(discrepancy),largestPairDisagreements=rows[:15],
        accuracyScope='Distances measure the previous saved pairing against equal shared UV addresses on AF. They are correspondence disagreement, not independently verified anatomical error. UV equality is by construction; hidden crotch accuracy is unmeasured. Donor projection adds uncertainty, especially race/garment-dependent skin.',
        localMethod='Historic polygon grid map plus harmonic displacement correction fixed to UV-covered boundary; project gap samples onto cleaned vanilla. Small gaps use the same boundary continuation. Original AF topology retained.',
        limitations='Hard donor priority can cause local joins; opposite-face count is a screening diagnostic requiring review. Nearest surface binding does not prove anatomical correspondence. No existing points or mesh replaced.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    render(af,vf,mapped,old,grid,mode)
    chest_review(af,vf,mapped,old)
    print(json.dumps({k:report[k] for k in ['coveredVertices','smallGapVertices','localCrotchGridVertices','joinEdgeLengthMm','opposedToNearestVanillaFace','previousPairDisagreementWithSharedUvMm']},indent=2),flush=True)

def safe_normals(p,t):
    cross=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    n=np.zeros_like(p)
    for k in range(3):np.add.at(n,t[:,k],cross)
    length=np.linalg.norm(n,axis=1);n[length<1e-12]=[0,0,1];return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-15)

def chest_review(af,vf,mapped,old):
    t=af['triangles'];vp=vf['position'];vt=vf['triangles']
    cent=vp[vt].mean(1);select=(abs(cent[:,0])<155)&(cent[:,1]>1100)&(cent[:,1]<1380)&(cent[:,2]>20)
    surface=vp[vt[select]];report={}
    for label,p in [('previous',old),('hybrid',mapped)]:
        c=p[t].mean(1);keep=(abs(c[:,0])<135)&(c[:,1]>1130)&(c[:,1]<1350)&(c[:,2]>35)
        dist,_,_=closest_surface(c[keep],surface);report[label]=stats(dist)
    im=Image.new('RGB',(1800,1100),'#18202a');d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',23)
    for row,(view,bounds) in enumerate([('front',(-140,140,1125,1355)),('side',(-30,160,1125,1355))]):
        for col,(label,p,faces) in enumerate([('Accepted vanilla / unchanged',vp,vt),('Previous grid map',old,t),('Shared UV + local grid',mapped,t)]):
            n=safe_normals(p,faces);a=np.linalg.norm(np.cross(p[faces[:,1]]-p[faces[:,0]],p[faces[:,2]]-p[faces[:,0]]),axis=1)>1e-9
            layer,_,_=raster(p[faces[a]],view,bounds,(600,480),vertex_normals=n[faces[a]])
            im.paste(layer,(col*600,row*525+40));d.text((col*600+12,row*525+5),label,font=font,fill='white')
    d.text((12,1060),'Identical camera and lighting; normals recalculated from each surface. Mapping candidate, not accepted mesh.',font=font,fill='white')
    im.save(OUT/'chest-surface-check.png');(OUT/'chest-surface-check.json').write_text(json.dumps(report,indent=2)+'\n')

def render(af,vf,mapped,old,grid,mode,previous_label='Previous grid map',current_label='Shared UV + local grid'):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22)
    views=[('front',(-150,150,1120,1360),'Chest'),('front',(-155,155,790,1030),'Pelvis / front'),('back',(-155,155,790,1030),'Pelvis / rear'),('under',(-110,110,-130,115),'Crotch / underside')]
    t=af['triangles'];v=af['position']
    palette=np.array([[91,171,190],[235,180,100],[194,135,205]])
    for filename,columns in [('test-grid-comparison.png',[(v,'AF / source'),(old,previous_label),(mapped,current_label)]),('mapping-methods.png',[(v,'AF / mapping sources'),(mapped,'Vanilla / mapping sources')])]:
        im=Image.new('RGB',(600*len(columns),480*4+80),'#18202a');d=ImageDraw.Draw(im)
        for row,(view,bounds,label) in enumerate(views):
            for col,(p,title) in enumerate(columns):
                # Drop degenerate triangles for viewing, retain/report their
                # original indices in mapping data instead of hiding the defect.
                a=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)>1e-9
                ti=np.flatnonzero(a)
                layer,f,b=raster(p[t[a]],view,bounds,(600,430),vertex_normals=safe_normals(p,t)[t[a]])
                rgb=np.array(layer);good=f>=0;fi=ti[f[good]];bc=b[good]
                if filename=='mapping-methods.png':rgb[good]=(rgb[good]*.3+np.einsum('ni,nij->nj',bc,palette[mode][t[fi]])*.7).astype(np.uint8)
                else:
                    g=np.einsum('ni,nij->nj',bc,grid[t[fi]])[:,[0,2] if view=='under' else [0,1]]
                    # World-axis checker intersections, 20 mm, 0.8 mm lines.
                    line=(abs(g-np.rint(g))<.025).sum(1)>=1
                    colors=np.tile([105,242,220],(len(fi),1))
                    colors[(mode[t[fi]]==1).any(1)]=[235,180,100]
                    colors[(mode[t[fi]]==2).any(1)]=[224,150,240]
                    pix=rgb[good];pix[line]=colors[line];rgb[good]=pix
                im.paste(Image.fromarray(rgb),(col*600,row*480+45));d.text((col*600+12,row*480+10),label+' / '+title,font=font,fill='white')
        d.text((15,1930),'Cyan: shared UV   Gold: small-gap continuation   Purple: local crotch grid. Inputs unchanged.',font=font,fill='white')
        im.save(OUT/filename)

if __name__=='__main__':run()
