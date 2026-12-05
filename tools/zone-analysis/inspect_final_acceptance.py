"""Source-frame orientation and finite-surface evidence for saved final fits."""
import sys,json,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_solve import polar,triangle_frames
from compare_af_bases import closest_surface
from zone_layers import layer_rows
from zone_skin_clearance import skin_pairs
from zone_native_shells import detect,counterpart_contact
from mesh_crossings import crossing_pairs,paired_intersections
from zone_contact_geometry import proper_mask
from zone_shell_contacts import classifier
from zone_shell_coherence import detect as detect_shells
BASE=ROOT.parent/'Aetherform Refit Tool/outputs'

def inspect(case,folder,out):
    prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';mesh=dict(np.load(prep/'source.npz'));p,t,native=mesh['position'],mesh['triangles'],mesh['sourceFace'];folder=Path(folder);q=np.load(folder/'zone-candidate/mesh.npz')['position'];initial=np.load(folder/'initial-body-field/mesh.npz')['position'];binding=np.load(folder/'bindings.npz');r=json.loads((folder/'result.json').read_text());report=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];source=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);current=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]);reference=np.zeros_like(source);skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);methods=[]
    for zone in report['zones']:
        ids=np.flatnonzero(fz==zone['id']);model=zone.get('effectiveModel',zone['model']);kind=zone.get('carrier',{}).get('kind');R=None
        if zone.get('carrier'):
            parents=np.flatnonzero(fz==zone['carrier']['zone']);_,hit,_=closest_surface(p[t[ids]].mean(1),p[t[parents]]);host=parents[hit];R=triangle_frames(q[t[host]])@triangle_frames(p[t[host]]).transpose(0,2,1);method='source-addressed local carrier frame'
        elif model=='supported-sheet':R=np.broadcast_to(r['solve']['assemblyFrame'],(len(ids),3,3));method='assembly support frame'
        else:R=polar(binding['bodyRotation'][t[ids]].mean(1));method='body source frame'
        reference[ids]=np.einsum('nij,nj->ni',R,source[ids]);methods.append(dict(zone=zone['id'],method=method))
    cosine=np.sum(reference*current,axis=1)/np.maximum(np.linalg.norm(reference,axis=1)*np.linalg.norm(current,axis=1),1e-20);valid=np.linalg.norm(source,axis=1)>1e-9;opposed=np.flatnonzero(valid&(cosine<=0));ratio=np.linalg.norm(current,axis=1)/np.maximum(np.linalg.norm(source,axis=1),1e-20)
    proof=detect(mesh,report);shell_pairs,_=detect_shells(mesh,fz,report,partial_zone_patches=True);shell_contact=classifier(mesh,fz,shell_pairs,proof);src=crossing_pairs(p[t],p[t],self_faces=t);raw=crossing_pairs(q[t],q[t],self_faces=t);keys=lambda pair:{tuple(sorted(map(int,row))) for row in native[pair] if row[0]!=row[1]};baseline=keys(src);novel=np.array([pair for pair in raw if native[pair[0]]!=native[pair[1]] and tuple(sorted(map(int,native[pair]))) not in baseline],int).reshape(-1,2);paired=np.array([shell_contact(int(a),int(b)) for a,b in novel],bool);independent=novel[~paired]
    # Preserve the established source-region baseline: inherited source
    # contact regions are recorded separately, not silently reclassified as
    # new garment defects when a refined chord changes their contact type.
    proper_novel=novel[proper_mask(q,t,novel)];proper_independent=np.array([pair for pair in proper_novel if not shell_contact(int(pair[0]),int(pair[1]))],int).reshape(-1,2)
    cloth=dict(np.load(folder/'cloth-layer-witnesses.npz'));keep=np.array([not shell_contact(int(a),int(b)) for a,b in np.c_[cloth['childFace'],cloth['hostFace']]],bool);cloth={k:v[keep] for k,v in cloth.items()};rows=layer_rows(p,t,q,fz,report,skin,cloth=cloth,finite_hosts=True);bad=[]
    if rows:
        C,bound,kinds=rows;deficit=bound-C@q.ravel()
        for row in np.flatnonzero(deficit>1e-3):
            ids=np.unique(C[row].indices//3);bad.append(dict(row=int(row),kind=kinds[row],deficitMm=float(deficit[row]),vertices=ids.tolist(),centre=q[ids].mean(0).tolist()))
    data=dict(case=case,sourceOpposedFaces=[dict(face=int(f),nativeFace=int(native[f]),zone=int(fz[f]),cosine=float(cosine[f]),areaRatio=float(ratio[f]),centre=q[t[f]].mean(0).tolist()) for f in opposed],sourceOrientationMethods=methods,rawNovelPairs=novel.tolist(),provenNativeCounterpartPairs=int(paired.sum()),independentNovelPairs=independent.tolist(),finiteLayerDeficits=bad,oldDeclineReasons=r.get('declineReasons'),uvConflicts=r['bodyBinding']['uvConflictVertices'],uncertainAreaFraction=r['uncertainAreaFraction'])
    data.update(properNovelPairs=proper_novel.tolist(),properIndependentNovelPairs=proper_independent.tolist(),boundaryOnlyNovelPairs=novel[~proper_mask(q,t,novel)].tolist())
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/(case+'.json')).write_text(json.dumps(data,indent=2));print(case,'orientation',len(opposed),'raw/independent/proper',len(novel),len(independent),len(proper_independent),'finite deficits',len(bad),'uv',len(data['uvConflicts']),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cases',nargs='+',required=True);a.add_argument('--runs',required=True);a.add_argument('--output',required=True);v=a.parse_args()
    for case in v.cases:inspect(case,Path(v.runs)/case/'medium',v.output)
