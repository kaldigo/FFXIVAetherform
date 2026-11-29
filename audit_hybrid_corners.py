"""Audit actual AF face-corner UV bindings, separately from flat face interiors.

Read-only inputs. Every native reference is an explicit triangle/barycentric
location on the cleaned 4x vanilla surface. Shared vertices are checked using
ALL of their corner UV addresses, not the largest incident face's address.
"""
import csv,json
from pathlib import Path
import numpy as np
import build_hybrid_uv_map as h

OUT=Path('outputs/hybrid-corner-audit-v1')
MAPPING=Path('outputs/hybrid-uv-map-v2/mapping.npz')
UV_PATH=None

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    af=np.load(h.AF);vf=np.load(h.VF);m=np.load(MAPPING)
    t=af['triangles'];uv=af['uv'] if UV_PATH is None else np.load(UV_PATH)['alignedUv'];p=m['mappedPosition'];vp=vf['position'];vt=vf['triangles'];mode=m['mode'];donor=m['donor']
    protected=[h.AF,h.VF,MAPPING]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'))
    hashes={str(path):h.sha(path) for path in protected}
    if UV_PATH is not None:hashes[str(UV_PATH)]=h.sha(UV_PATH)
    _,vu,valid=h.native_material_surface(vf);valid&=vf['originalWorkingFace']>=0
    target=np.full((len(t),3,3),np.nan);face=np.full((len(t),3),-1,int);bary=np.zeros((len(t),3,3))
    for slot in ['top','legs']:
        ids=np.flatnonzero(af['group']==slot);fs=np.flatnonzero((vf['group']==slot+'_skin')&valid)
        f,b=h.addresses(vu[fs],uv[ids].reshape(-1,2));found=f>=0
        sf=np.full(len(f),-1,int);sf[found]=fs[f[found]]
        pos=np.full((len(f),3),np.nan);pos[found]=np.einsum('ni,nij->nj',b[found],vp[vt[sf[found]]])
        target[ids]=pos.reshape(-1,3,3);face[ids]=sf.reshape(-1,3);bary[ids]=b.reshape(-1,3,3)
    found=face>=0;error=np.linalg.norm(p[t]-target,axis=2)
    direct=found&(donor[t]>=0)&(donor[t]<2)
    estimated=found&(mode[t]!=0)
    donor_guided=found&(donor[t]>=2)
    # Group exact corner addresses by shared AF vertex and assess whether
    # distinct charts actually demand different 3D locations.
    flat_ids=t.ravel();flat_hit=np.flatnonzero(found.ravel());order=flat_hit[np.argsort(flat_ids[flat_hit],kind='stable')]
    counts=np.bincount(flat_ids[flat_hit],minlength=len(p));ends=np.cumsum(counts);starts=np.r_[0,ends[:-1]]
    bound=np.zeros(len(p),bool);conflict=np.zeros(len(p),bool);spread=np.zeros(len(p));proposal=p.copy();proposal_face=np.full(len(p),-1,int);proposal_bary=np.zeros_like(p)
    rows=[];multi_uv=[];slot_key=np.repeat((af['group']=='legs')[:,None],3,axis=1).ravel()
    for vertex in np.flatnonzero(counts):
        ii=order[starts[vertex]:ends[vertex]]
        addresses=np.c_[uv.reshape(-1,2)[ii].round(9),slot_key[ii]];_,first=np.unique(addresses,axis=0,return_index=True);ii=ii[first]
        q=target.reshape(-1,3)[ii];diameter=float(np.linalg.norm(q[:,None]-q[None,:],axis=2).max());spread[vertex]=diameter
        bound[vertex]=diameter<=1e-4;conflict[vertex]=not bound[vertex]
        representative=ii[0];proposal[vertex]=target.reshape(-1,3)[representative];proposal_face[vertex]=face.ravel()[representative];proposal_bary[vertex]=bary.reshape(-1,3)[representative]
        row=dict(vertex=int(vertex),distinctAvailableUvAddresses=len(ii),referenceSpreadMm=diameter,currentCornerErrorMm=float(error.ravel()[ii].max()),currentMethod=int(mode[vertex]),cornerIds=ii.tolist(),uvAddresses=uv.reshape(-1,2)[ii].tolist(),targetLocationsMm=q.tolist())
        rows.append(row)
        if len(ii)>1:multi_uv.append(row)
    restored=bound&(np.linalg.norm(proposal-p,axis=1)>1e-4)
    largest=sorted(rows,key=lambda row:row['currentCornerErrorMm'],reverse=True)
    # All vertices already lie on vanilla; that is a different invariant from
    # landing at the UV-prescribed location on that surface.
    replay=np.einsum('ni,nij->nj',m['vanillaBary'],vp[vt[m['vanillaFace']]])
    report=dict(role='Face-corner UV correspondence audit; no flat-face-centre error criterion',inputHashes=hashes,
        afVertices=len(p),afFaceCorners=int(t.size),nativeReferencedCorners=int(found.sum()),cornersWithoutRetainedNativeUvReference=int((~found).sum()),
        currentDirectNativeCornerErrorMm=h.stats(error[direct]),currentEstimatedCornerErrorWhereNativeReferenceExistsMm=h.stats(error[estimated]),currentDonorGuidedCornerErrorWhereNativeReferenceExistsMm=h.stats(error[donor_guided]),
        vertexSurfaceAddressReplayErrorMm=h.stats(np.linalg.norm(replay-p,axis=1)),
        verticesWithNativeCornerReference=int((counts>0).sum()),consistentNativeVertexBindings=int(bound.sum()),conflictingNativeVertexBindings=int(conflict.sum()),
        verticesWithMultipleAvailableNativeUvAddresses=len(multi_uv),multiAddressReferenceSpreadMm=h.stats([row['referenceSpreadMm'] for row in multi_uv]),
        consistentVerticesMovedAwayFromNativeCornerBinding=int(restored.sum()),restorableCornerDisplacementMm=h.stats(np.linalg.norm(proposal[restored]-p[restored],axis=1)),
        largestCornerDisagreements=largest[:20],conflicts=sorted([row for row in rows if conflict[row['vertex']]],key=lambda row:row['referenceSpreadMm'],reverse=True),
        interpretation='Direct exact corner bindings should be preserved. Distinct UV coordinates alone do not prove a geometric conflict. Missing native references require separate donor/estimate evaluation. Flat triangle-centre disagreement is not corner placement error. The proposal records one exact surface address for each consistent native vertex; it is binding data, not a completed wrap or modified accepted mesh.')
    np.savez_compressed(OUT/'corner-bindings.npz',triangles=t,uv=uv,cornerTargetPosition=target,cornerVanillaFace=face,cornerVanillaBary=bary,cornerErrorMm=error,cornerHasNativeReference=found,
        vertexHasConsistentNativeBinding=bound,vertexHasConflictingNativeBinding=conflict,vertexReferenceSpreadMm=spread,proposedPosition=proposal,proposedVanillaFace=proposal_face,proposedVanillaBary=proposal_bary)
    with (OUT/'CornerAudit.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['AF_face','corner','AF_vertex','native_reference','current_error_mm','current_mode','donor','u','v'])
        for f in range(len(t)):
            for c in range(3):writer.writerow([f,c,int(t[f,c]),int(found[f,c]),float(error[f,c]) if found[f,c] else '',int(mode[t[f,c]]),int(donor[t[f,c]]),*uv[f,c]])
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(h.sha(path)==value for path,value in hashes.items())
    print(json.dumps({k:report[k] for k in report if k not in ['inputHashes','largestCornerDisagreements','conflicts','interpretation']},indent=2),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default=str(OUT));parser.add_argument('--mapping',default=str(MAPPING));parser.add_argument('--uv')
    args=parser.parse_args();OUT=Path(args.output);MAPPING=Path(args.mapping);UV_PATH=Path(args.uv) if args.uv else None;run()
