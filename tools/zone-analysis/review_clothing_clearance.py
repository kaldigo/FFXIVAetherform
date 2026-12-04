"""Audit and render clothing clearance against the preceding skin-safe geometry."""
import argparse
from review_acceptance_regions import *
from zone_layers import crossing_audit
from inspect_layer_contacts import strict
from mesh_crossings import crossing_pairs
from zone_shell_coherence import detect
from zone_native_shells import detect as detect_native,counterpart_contact

def review(folder):
    folder=Path(folder);rows=[]
    for dest in sorted(folder.iterdir()):
        if not (dest/'clearance.json').exists():continue
        case=dest.name;r=json.loads((dest/'clearance.json').read_text());prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';old=INPUT/case/'medium';source=np.load(prep/'source.npz');before=np.load(r['beforeMesh']);after=np.load(dest/'zone-candidate/mesh.npz');p,t,native=source['position'],source['triangles'],source['sourceFace'];a,q=before['position'],after['position'];zones=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in fz]);cf=np.flatnonzero(~skin)
        cache=dest/'audit.json'
        if cache.exists():audit=json.loads(cache.read_text())
        else:
            audit=crossing_audit(p,q,t,native)
            previous=BASE/'zone-skin-clearance-v3'/case/'audit.json'
            previous=json.loads(previous.read_text()) if previous.exists() else json.loads((old/'result.json').read_text())['crossings']
            prior=set(map(tuple,previous['novelNativeCrossingPairs']));current=set(map(tuple,audit['novelNativeCrossingPairs']));cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
            audit.update(introducedNativeRegions=[list(v) for v in sorted(current-prior)],removedNativeRegions=len(prior-current),orientationChanges=int((np.sum(cross(q)*cross(a),axis=1)<=0).sum()),minimumFaceAreaRatio=float((np.linalg.norm(cross(q),axis=1)/np.maximum(np.linalg.norm(cross(a),axis=1),1e-20)).min()),unchangedAttributes=all(np.array_equal(before[k],after[k]) for k in ['triangles','uv','weights','sourceFace','sourceBarycentric']))
            sourcepairs=cf[crossing_pairs(p[t[cf]],p[t[cf]],self_faces=t[cf])];inherited={tuple(sorted(map(int,v))) for v in native[sourcepairs]};pairs=cf[crossing_pairs(q[t[cf]],q[t[cf]],self_faces=t[cf])];pairs=np.array([v for v in pairs if native[v[0]]!=native[v[1]] and tuple(sorted(map(int,native[v]))) not in inherited],int).reshape(-1,2);hit,depth=strict(q[t[pairs[:,0]]],q[t[pairs[:,1]]]);audit.update(remainingDenseClothingPairs=pairs.tolist(),remainingStrictPairs=int(hit.sum()),maximumPlaneStraddleMm=float(depth.max(initial=0)))
            dump(cache,audit)
        if 'introducedIndependentNativeRegions' not in audit:
            native_shells=detect_native(dict(source),zones) if 'nativeShellEvidence' in r else None
            sp,_=detect(dict(source),fz,zones,partial_zone_patches=True);first=np.full(len(p),len(t),int);np.minimum.at(first,t.ravel(),np.repeat(np.arange(len(t)),3));families={tuple(sorted(map(int,fz[first[v]]))) for v in sp}
            n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
            def paired(v):return counterpart_contact(native_shells,int(native[v[0]]),int(native[v[1]])) or (tuple(sorted(map(int,fz[v]))) in families and float(n[v[0]]@n[v[1]])<-.98)
            remain=np.asarray(audit['remainingDenseClothingPairs'],int).reshape(-1,2);independent=np.array([v for v in remain if not paired(v)],int).reshape(-1,2);counterpart=np.array([v for v in remain if paired(v)],int).reshape(-1,2)
            independent_native={tuple(sorted(map(int,v))) for v in native[independent]}
            audit.update(remainingIndependentDensePairs=independent.tolist(),remainingPairedShellDensePairs=counterpart.tolist(),introducedIndependentNativeRegions=[v for v in audit['introducedNativeRegions'] if tuple(v) in independent_native])
            audit['safeCandidate']=bool(not audit['introducedIndependentNativeRegions'] and not audit['orientationChanges'] and audit['unchangedAttributes'] and r['remainingNovelSkinClothPairs']<=r['initialNovelSkinClothPairs'])
            dump(cache,audit)
        print(case,'clothing',r['initialClothingPairs'],'->',r['remainingClothingPairs'],'introduced native',len(audit['introducedNativeRegions']),'orientation',audit['orientationChanges'],flush=True)
        diagnostic_path=folder.parent/f'{case}.json'
        if not diagnostic_path.exists():diagnostic_path=BASE/'zone-clothing-clearance-v1'/f'{case}.json'
        diagnostic=json.loads(diagnostic_path.read_text());pairs=np.array(diagnostic['densePairs'],int).reshape(-1,2);flagged=np.unique(pairs);colors=np.where(skin[:,None],[[96,169,189]],[[219,181,101]]);marked=colors.copy();mask=np.zeros(len(t),bool);counterpart=np.unique(np.asarray(audit['remainingPairedShellDensePairs'],int));remaining=np.unique(np.asarray(audit['remainingIndependentDensePairs'],int));mask[np.r_[remaining,counterpart]]=True;marked[counterpart]=[90,135,245];marked[remaining]=[246,68,67]
        if len(flagged):
            points=a[t[flagged]].mean(1);edges=cKDTree(points).query_pairs(45.,output_type='ndarray');matrix=coo_matrix((np.ones(len(edges)*2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(flagged),len(flagged)));n,labels=connected_components(matrix);groups=[flagged[labels==i] for i in range(n)];groups.sort(key=lambda g:-len(g));ns=[normals(v,t) for v in [p,a,q]]
            regions=[]
            for i,faces in enumerate(groups,1):
                if i>4:break
                path=dest/f'region-{i:02d}.png'
                if not path.exists():region_image(case,i,faces,[p,a,q],t,colors,marked,mask,[],dest,ns,state_labels=['Vanilla reference','Before / skin-clearance fit','After / layer clearance','After / contacts'],legend=['Red: independent layers. Blue: paired-shell contacts, still audited.','Normal maps OFF. Source topology, UVs, bone weights and physics ownership unchanged.'])
                regions.append(dict(id=i,denseFaces=faces.tolist(),remainingFlaggedFaces=int(mask[faces].sum())))
            dump(dest/'regions.json',regions)
        audit['retainedCandidate']=bool(audit['safeCandidate'] and (r['remainingClothingPairs']<r['initialClothingPairs'] or r['initialClothingPairs']==0))
        dump(cache,audit)
        rows.append(dict(case=case,clearance=r,audit=audit))
    dump(folder/'review.json',rows)
    page='<html><meta charset="utf-8"><style>body{background:#18202a;color:white;font:18px system-ui}img{max-width:100%}a{color:#7cddfa}</style><h1>Clothing-layer clearance</h1><p>Source / preceding skin-clearance result / current / remaining crossing faces. Red: independent layers; blue: verified paired shell sides (still reported). Texture maps OFF. Existing fits unchanged. Rejected trials are retained for diagnosis.</p>'
    for r in rows:
        case=r['case'];v=r['clearance'];a=r['audit'];page+=f'<h2>{case}: {"RETAINED CANDIDATE" if a["retainedCandidate"] else "PREVIOUS FIT RETAINED — TRIAL BELOW NOT ADOPTED"}</h2><p>Trial remaining independent contacts: {len(a["remainingIndependentDensePairs"])}; paired-shell contacts: {len(a["remainingPairedShellDensePairs"])}. Maximum trial adjustment {v["maximumMovementMm"]:.3f} mm; skin {v["initialNovelSkinClothPairs"]} → {v["remainingNovelSkinClothPairs"]}.</p>'
        for image in sorted((folder/case).glob('region-*.png')):page+=f'<img loading="lazy" src="{case}/{image.name}">'
    (folder/'index.html').write_text(page,encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);review(p.parse_args().folder)
