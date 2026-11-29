"""Locate where shared-vertex UV target disagreements first appear."""
import json
from pathlib import Path
import numpy as np
import build_hybrid_uv_map as h
from compare_af_bases import load_af

OUT=Path('outputs/uv-target-conflict-trace')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    report=json.loads(Path('outputs/hybrid-corner-audit-v1/report.json').read_text())
    af=np.load(h.AF);vf=np.load(h.VF);working=np.load('outputs/working-body-4x/body-fit-reference.npz')
    flat,vu,valid=h.native_material_surface(vf);valid&=vf['originalWorkingFace']>=0
    donor=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz')
    # Rule out accidental changes to AF's UVs during fitting preparation.
    for slot,name in [('top','af_top_01'),('legs','af_dwn_04')]:
        native_af=load_af(Path('../.work/resolver-preparation-20261118/bodies')/(name+'.json'))
        np.testing.assert_array_equal(native_af['uv'],af['uv'][af['group']==slot])
    t=af['triangles'];results=[]
    for item in [report['conflicts'][i] for i in [0,1,2,3,4]]:
        vertex=item['vertex'];q=np.array(item['uvAddresses']);slot=af['group'][np.flatnonzero((t==vertex).any(1))[0]];key='stock_top' if slot=='top' else 'stock_legs'
        u=donor[key+'_uv'];p=donor[key+'_p'];nf,nb=h.addresses(u,q);assert (nf>=0).all()
        raw=np.einsum('ni,nij->nj',nb,p[nf])
        fs=np.flatnonzero((vf['group']==slot+'_skin')&valid);cf,cb=h.addresses(vu[fs],q);assert (cf>=0).all();cf=fs[cf]
        cp=np.einsum('ni,nij->nj',cb,vf['position'][vf['triangles'][cf]])
        fp=np.einsum('ni,nij->nj',cb,flat[cf])
        wf=vf['sourceWorkingFace'][cf];wb=vf['sourceWorkingBary'][cf]
        raw_work=np.einsum('fci,fcij->fcj',wb,working['rawPosition'][working['triangles'][wf]])
        rp=np.einsum('ni,nij->nj',cb,raw_work)
        def spread(x):return float(np.linalg.norm(x[:,None]-x[None,:],axis=2).max())
        row=dict(afVertex=vertex,slot=str(slot),afPositionMm=af['position'][vertex].tolist(),uv=q.tolist(),
            rawNativeTargetsMm=raw.tolist(),rawNativeTargetSpreadMm=spread(raw),
            currentFlatLineageTargetsMm=fp.tolist(),flatLineageTargetSpreadMm=spread(fp),nativeToFlatLineageDifferenceMm=np.linalg.norm(raw-fp,axis=1).tolist(),
            rawReconstructedTargetsMm=rp.tolist(),rawReconstructedSpreadMm=spread(rp),cleaned4xTargetsMm=cp.tolist(),cleaned4xSpreadMm=spread(cp),
            nativeTriangles=nf.tolist(),nativeBarycentric=nb.tolist(),currentTriangles=cf.tolist(),currentBarycentric=cb.tolist(),
            workingParents=wf.tolist(),workingNativeParents=working['cornerNativeFace'][wf].tolist())
        # If a lookup lands exactly at a native vertex, inspect ALL native UV
        # coordinates at that same XYZ. A real material seam must close there.
        exact=[]
        for j,point in enumerate(raw):
            distance=np.linalg.norm(p.reshape(-1,3)-point,axis=1);keep=distance<1e-5
            if not keep.any():continue
            native_uv=np.unique(u.reshape(-1,2)[keep],axis=0)
            uv_distance=np.linalg.norm(q[:,None]-native_uv[None,:],axis=2);nearest=uv_distance.argmin(1)
            close_f,close_b=h.addresses(u,native_uv);assert (close_f>=0).all()
            close_p=np.einsum('ni,nij->nj',close_b,p[close_f])
            clean_f,clean_b=h.addresses(vu[fs],native_uv);clean_ok=clean_f>=0
            clean_p=np.einsum('ni,nij->nj',clean_b[clean_ok],vf['position'][vf['triangles'][fs[clean_f[clean_ok]]]])
            exact.append(dict(addressIndex=j,nativePositionMm=point.tolist(),nativeUvAtSameVertex=native_uv.tolist(),
                nativeSeamClosureMaxMm=float(np.linalg.norm(close_p-point,axis=1).max()),nativeSeamClosureOnCleaned4xMm=spread(clean_p) if len(clean_p)>1 else None,
                nearestNativeUvToEachAfAddress=native_uv[nearest].tolist(),afMinusNativeUv=(q-native_uv[nearest]).tolist(),afMinusNativePixels2048=((q-native_uv[nearest])*2048).tolist()))
        row['exactNativeVertexSeamWitnesses']=exact
        results.append(row)
    (OUT/'trace.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps([{k:r[k] for k in ['afVertex','slot','rawNativeTargetSpreadMm','flatLineageTargetSpreadMm','nativeToFlatLineageDifferenceMm','rawReconstructedSpreadMm','cleaned4xSpreadMm','nativeBarycentric']}for r in results],indent=2))

if __name__=='__main__':run()
