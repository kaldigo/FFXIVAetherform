"""Replace donor fallback with a boundary-conforming, coverage-ranked lookup."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import build_hybrid_uv_map as h
import refine_hybrid_uv_map as r
from clean_reference import graph
from compare_af_bases import region
from donor_surface_lookup import DonorLookup,OUT as LOOKUP
from reference_surface import write_obj

OUT=Path('outputs/constrained-donor-map-v5')
SOURCE=Path('outputs/aligned-corner-map-v4/mapping.npz')

def run():
    OUT.mkdir(parents=True,exist_ok=True);m=np.load(SOURCE);af=np.load(h.AF);vf=np.load(h.VF);lookup=DonorLookup(vf)
    paths=[h.AF,h.VF,SOURCE,LOOKUP/'boundary-donors.npz',Path('outputs/uv-boundary-alignment-v1/aligned-uv.npz')]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'));hashes={str(p):h.sha(p)for p in paths}
    v=af['position'];t=af['triangles'];uv=m['alignedUv'];p=m['mappedPosition'].copy();previous=p.copy();native=m['lockedNativeCornerVertex'];vp=vf['position'];vt=vf['triangles']
    slots=np.full(len(v),'legs',dtype='<U4');slots[np.unique(t[af['group']=='top'])]='top'
    regions=np.empty(len(v),dtype='<U40')
    for slot in ['top','legs']:regions[slots==slot]=region(v[slots==slot],slot)
    area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)/6;weight=np.bincount(t.ravel(),weights=np.repeat(area,3),minlength=len(v))
    cv=t.ravel();cs=np.repeat(af['group'],3);cq=uv.reshape(-1,2);candidates={};coverage={};ranking={}
    # Evaluate all donors before selecting one. Coverage scores are measured
    # on this region's missing AF surface, not on unrelated skin elsewhere.
    for source,key in enumerate(r.KEYS[2:],2):
        slot='legs'if 'legs'in key else 'top';ci=np.flatnonzero(~native[cv]&(cs==slot));raw,ok,canonical=lookup.sample(key,cq[ci]);found=ci[ok]
        target,face,bary,distance=lookup.bind(key,raw[ok]);rows=np.full(len(cv),-1,int);rows[found]=np.arange(len(found));available=np.zeros(len(v),bool);pick=np.full(len(v),-1,int);spread=np.full(len(v),np.nan)
        order=found[np.argsort(cv[found],kind='stable')];counts=np.bincount(cv[found],minlength=len(v));ends=np.cumsum(counts);starts=np.r_[0,ends[:-1]]
        for vertex in np.flatnonzero(counts):
            corners=order[starts[vertex]:ends[vertex]];ii=rows[corners];q=target[ii];spread[vertex]=np.linalg.norm(q[:,None]-q[None,:],axis=2).max()
            if spread[vertex]<1e-4:available[vertex]=True;pick[vertex]=ii[0]
        candidates[source]=(available,pick,target,face,bary,distance,rows,canonical,ci,spread)
        coverage[key]={name:dict(vertices=int((available&(regions==name)).sum()),areaMm2=float(weight[available&(regions==name)].sum()))for name in np.unique(regions[slots==slot])}
        print('Coverage',key,int(available.sum()),flush=True)
    for slot in ['top','legs']:
        sources=[i for i in candidates if ('legs'if 'legs'in r.KEYS[i]else 'top')==slot]
        for name in np.unique(regions[slots==slot]):
            ranking[name]=sorted(sources,key=lambda i:(-coverage[r.KEYS[i]][name]['areaMm2'],-sum(x['areaMm2']for x in coverage[r.KEYS[i]].values()),i))
    donor=np.full(len(v),-1,int);guide=np.zeros(len(v),bool);face=m['vanillaFace'].copy();bary=m['vanillaBary'].copy();projection=np.full(len(v),np.nan);chosen_spread=np.full(len(v),np.nan)
    corner_owner=np.full(len(cv),-1,int);corner_target=np.full((len(cv),3),np.nan)
    for name,priority in ranking.items():
        for source in priority:
            available,pick,target,ff,bb,dd,rows,canonical,ci,spread=candidates[source];ids=np.flatnonzero((regions==name)&~native&~guide&available);ii=pick[ids]
            p[ids]=target[ii];face[ids]=ff[ii];bary[ids]=bb[ii];projection[ids]=dd[ii];guide[ids]=True;donor[ids]=source;chosen_spread[ids]=spread[ids]
            # All aliases use the same physical donor lookup; no seam-target averaging.
            cc=np.flatnonzero(np.isin(cv,ids));rr=rows[cc];supported=rr>=0;cc=cc[supported];rr=rr[supported];corner_owner[cc]=source;corner_target[cc]=target[rr]
    locked=native|guide;estimate=~locked;unknown=np.flatnonzero(estimate);known=np.flatnonzero(locked);avg,_=graph(v,t);L=diags(np.ones(len(v)))-avg
    delta=np.zeros_like(v);delta[known]=p[known]-previous[known];delta[unknown]=spsolve(L[unknown][:,unknown].tocsc(),-L[unknown][:,known]@delta[known]);p[unknown]=previous[unknown]+delta[unknown]
    centre=m['centreConstrainedVertex'];meaningful=centre[native[centre]&(abs(v[centre,0])>1)];scale=float(np.median(p[meaningful,0]/v[meaningful,0]))
    lower=np.flatnonzero(estimate&(slots=='legs'));upper=np.flatnonzero(estimate&(slots=='top'))
    _,mf,mb,_=h.bind(v[unknown]*[-1,1,1],v,t,af['group'],slots[unknown])
    for _ in range(6):
        counterpart=np.einsum('ni,nij->nj',mb,p[t[mf]])*[-1,1,1];p[unknown]=.5*(p[unknown]+counterpart)
        adjustable_centre=centre[estimate[centre]];p[adjustable_centre,0]=scale*v[adjustable_centre,0]
        p[lower],_,_=r.plane_bind(p[lower],vp,vt,vf['group'])
        if len(upper):p[upper],_,_,_=h.bind(p[upper],vp,vt,vf['group'],slots[upper])
    locked_target=p[locked].copy()
    free_centre=centre[estimate[centre]]
    initial_flags=int(r.defects(p,t,vf,af['group']).sum())
    quality=dict(initialFlags=initial_flags,remainingFlags=initial_flags,history=[]);repairs=[]
    if initial_flags:
        p,quality=r.repair_free_joins(p,v,t,vf,slots,locked,estimate,free_centre,scale,avg,mf,mb)
        p,repairs=r.untangle_local(p,v,t,vf,slots,locked,free_centre,scale)
    assert np.array_equal(p[locked],locked_target)
    # Preserve native positions and original native surface addresses bit for bit.
    p[estimate],face[estimate],bary[estimate],_=h.bind(p[estimate],vp,vt,vf['group'],slots[estimate])
    assert np.array_equal(p[native],previous[native]);assert not lookup.native[face[guide]].any()
    bad=r.defects(p,t,vf,af['group']);mode=np.where(locked,0,np.where((abs(v[:,0])<65)&(v[:,1]>800)&(v[:,1]<955),2,1));_,trace,_,_=r.centre_trace(v,t,p,m['mode'])
    error=np.linalg.norm(p[t]-m['cornerTargetPosition'],axis=2);found=m['cornerHasNativeReference'];donor_corner=corner_owner>=0;donor_error=np.linalg.norm(p[cv[donor_corner]]-corner_target[donor_corner],axis=1)
    report=dict(role='Native-fixed, boundary-conforming donor lookup candidate',inputHashes=hashes,nativeBoundVertices=int(native.sum()),nativePositionsBitwiseUnchanged=bool(np.array_equal(p[native],previous[native])),nativeCornerErrorMm=h.stats(error[found]),donorGuideVertices=int(guide.sum()),localEstimateVertices=int(estimate.sum()),donorVerticesOnNativeFaces=int(lookup.native[face[guide]].sum()),donorCornerErrorMm=h.stats(donor_error),donorAliasTargetSpreadMm=h.stats(chosen_spread[guide]),donorProjectionDistanceMm=h.stats(projection[guide]),coverage=coverage,regionalPriority={name:[r.KEYS[i]for i in order]for name,order in ranking.items()},selectedDonors={r.KEYS[i]:int((donor==i).sum())for i in candidates},orientationScreenFlags=np.flatnonzero(bad).tolist(),orientationScreenFlagCount=int(bad.sum()),freeJoinRepair=quality,localUnboundRepairs=repairs,protectedCrotchCentreTraceMm=h.stats(abs(trace[:,0])),donorMovementMm=h.stats(np.linalg.norm(p[guide]-previous[guide],axis=1)),scope='Native references remain fixed. Donor continuation is estimated UV correspondence over unobserved surface. No flat-face-centre fitting. Accepted meshes and previous wrap handoff unchanged.')
    replay=np.einsum('ni,nij->nj',bary,vp[vt[face]]);assert np.linalg.norm(replay-p,axis=1).max()<1e-8
    replace=dict(mappedPosition=p,vanillaFace=face,vanillaBary=bary,mode=mode,donor=np.where(native,(slots=='legs').astype(int),donor),donorGuidedVertex=guide,lockedUvGuidedVertex=locked,donorCornerOwner=corner_owner.reshape(-1,3),donorCornerTargetPosition=corner_target.reshape(-1,3,3),donorVertexTargetSpreadMm=chosen_spread,cornerErrorMm=error)
    np.savez_compressed(OUT/'mapping.npz',**{k:m[k]for k in m.files if k not in replace},**replace)
    write_obj(OUT/'AF-on-Vanilla-constrained-donors.obj',p,t,h.safe_normals(p,t)[t],af['uv'],af['group']);(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(h.sha(path)==value for path,value in hashes.items());print(json.dumps({k:report[k]for k in ['nativeBoundVertices','nativePositionsBitwiseUnchanged','donorGuideVertices','localEstimateVertices','selectedDonors','donorVerticesOnNativeFaces','orientationScreenFlagCount','protectedCrotchCentreTraceMm','donorAliasTargetSpreadMm']},indent=2),flush=True)
    h.OUT=OUT;h.render(af,vf,p,previous,m['testGrid'],mode,previous_label='Previous donor lookup',current_label='Boundary-conforming donors')
    import remap_aligned_corners as csv_export
    csv_export.OUT=OUT;csv_export.write_bindings_csv()

if __name__=='__main__':run()
