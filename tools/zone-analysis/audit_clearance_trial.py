"""Independent complete crossing and retained-attribute audit for clearance trials."""
from review_acceptance_regions import *
from zone_layers import crossing_audit
from zone_skin_clearance import skin_pairs
from zone_layer_crossings import separation_rows
from zone_solve import polar

def main(output):
    output=Path(output);records=[]
    for dest in sorted(output.iterdir()):
        if not (dest/'clearance.json').exists():continue
        if (dest/'audit.json').exists():
            records.append(json.loads((dest/'audit.json').read_text()));continue
        case=dest.name;prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';old=INPUT/case/'medium';mesh=np.load(prep/'source.npz');before=np.load(old/'zone-candidate/mesh.npz');after=np.load(dest/'zone-candidate/mesh.npz');p,t,native=mesh['position'],mesh['triangles'],mesh['sourceFace'];q=after['position'];prior=before['position'];zone=json.loads((prep/'zones.json').read_text());graph=np.load(prep/'constraint-graph.npz');binding=np.load(old/'bindings.npz')
        report=crossing_audit(p,q,t,native);previous=json.loads((old/'result.json').read_text())['crossings'];oldkeys=set(map(tuple,previous['novelNativeCrossingPairs']));newkeys=set(map(tuple,report['novelNativeCrossingPairs']));introduced=sorted(newkeys-oldkeys)
        cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
        report.update(previousNovelNativePairs=len(oldkeys),introducedNativePairs=[list(v) for v in introduced],orientationChangesFromPrevious=int((np.sum(cross(q)*cross(prior),axis=1)<=0).sum()),unchangedAttributes=all(np.array_equal(before[k],after[k]) for k in ['triangles','uv','weights','sourceFace','sourceBarycentric']),case=case)
        skin=np.array([zone['zones'][z].get('effectiveModel',zone['zones'][z]['model'])=='skin' for z in graph['faceZone']]);baseline={tuple(map(int,v)) for v in native[skin_pairs(p,t,skin)]};pairs=np.array([v for v in skin_pairs(q,t,skin) if tuple(map(int,native[v])) not in baseline],int).reshape(-1,2)
        frames=polar(binding['bodyRotation'][t[pairs[:,1]]].mean(1)) if len(pairs) else np.empty((0,3,3));data,summary=separation_rows(p,q,t,pairs,frames)
        report['remainingSkinPairs']=pairs.tolist();report['remainingPairConstraintProbe']=summary
        if data is not None:
            C,b=data;deficit=(b-C@q.ravel()).reshape(-1,9).max(1);report['remainingPairConstraintDeficitMm']=deficit.tolist()
        dump(dest/'audit.json',report);records.append(report);print(case,'native novel',len(oldkeys),'->',len(newkeys),'introduced',len(introduced),'orientation changes',report['orientationChangesFromPrevious'],flush=True)
    dump(output/'audit.json',records)

if __name__=='__main__':
    import argparse
    args=argparse.ArgumentParser();args.add_argument('--output',required=True);main(args.parse_args().output)
