"""Read-only source-contact, density and boundary-transfer audit.

Near-coincident open skin/cloth edges are evidence of source contour relations,
not permission to weld arbitrary coincident sheets. Candidate matches and
ambiguities are reported without changing a solver or a fit.
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from garment_topology import weld_garment
from garment_analysis import incidence,digest


def lift(mesh,native_triangles,edge,face):
    local=[int(np.flatnonzero(native_triangles[face]==vertex)[0]) for vertex in edge]
    other=3-sum(local);children=np.flatnonzero(mesh['sourceFace']==face)
    bary=mesh['sourceBarycentric'][children];on=abs(bary[:,:,other])<1e-12
    vertices=mesh['triangles'][children][on];parameter=bary[:,:,local[1]][on]
    vertices,k=np.unique(vertices,return_index=True);parameter=parameter[k];order=np.argsort(parameter)
    return vertices[order],parameter[order]


def run(output,batch='outputs/ten-shared-join-rerun-v1'):
    out=Path(output)
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True);root=Path(batch);reports=[]
    models=['c0201e0038_top','c0201e0773_top','c0201e0694_top']
    for model in models:
        base=root/model/'run';paths=[base/'reconstruction/normal-map-reference.npz',base/'deformation/mesh.npz',base/'bindings/bindings.npz',base/'analysis.json']
        hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);q=np.load(paths[1])['position'];b=np.load(paths[2]);a=json.loads(paths[3].read_text())
        v,t=weld_garment(s);inc=incidence(t);native_ids=s['sourceNativeVertex']
        skin=np.isin(np.arange(len(t)),np.unique(s['sourceFace'][a['skinFace']]))
        boundary=[(edge,hits[0]) for edge,hits in inc.items() if len(hits)==1]
        se=[(e,f) for e,f in boundary if skin[f]];ce=[(e,f) for e,f in boundary if not skin[f]]
        cp=np.array([v[list(e)] for e,f in ce]);tree=cKDTree(cp.mean(1))
        phases=dict(source=s['position'],initial=b['effectiveTargetAnchor']+np.einsum('nij,nj->ni',b['bodyRotation'],s['position']-b['sourceAnchor']),final=q)
        paired=[];ambiguous=[];tolerance=.01
        for edge,face in se:
            sp=v[list(edge)];candidates=[]
            for index in tree.query_ball_point(sp.mean(0),tolerance):
                e,f=ce[index];candidate=np.array(e)
                direct=np.linalg.norm(sp-v[candidate],axis=1);reverse=np.linalg.norm(sp-v[candidate[::-1]],axis=1)
                if reverse.max()<direct.max():candidate=candidate[::-1];direct=reverse
                if direct.max()<=tolerance:candidates.append((candidate,f,float(direct.max())))
            if len(candidates)>1:ambiguous.append(dict(skinNativeEdge=list(edge),candidateCount=len(candidates)))
            for cloth_edge,cloth_face,source_gap in candidates:
                si,su=lift(s,t,edge,face);ci,cu=lift(s,t,cloth_edge,cloth_face)
                record=dict(skinNativeEdge=list(edge),clothNativeEdge=cloth_edge.tolist(),skinNativeFace=face,clothNativeFace=cloth_face,
                            sourceEndpointGapMm=source_gap,nativeLengthMm=float(np.linalg.norm(sp[1]-sp[0])),
                            skinRefinedPoints=len(si),clothRefinedPoints=len(ci),
                            skinAllReconstructionHard=bool(np.isin(si,a['reconstructionHardVertices']).all()),
                            clothAllReconstructionHard=bool(np.isin(ci,a['reconstructionHardVertices']).all()),
                            skinUvBackedPoints=int(b['uvBackedVertex'][si].sum()),clothUvBackedPoints=int(b['uvBackedVertex'][ci].sum()),phases={})
                for name,position in phases.items():
                    cloth_at_skin=np.stack([np.interp(su,cu,position[ci,k]) for k in range(3)],axis=1)
                    gap=np.linalg.norm(position[si]-cloth_at_skin,axis=1)
                    def bend(ids,u,native_edge):
                        end=position[native_ids[np.asarray(native_edge)]]
                        line=(1-u[:,None])*end[0]+u[:,None]*end[1]
                        return float(np.linalg.norm(position[ids]-line,axis=1).max())
                    record['phases'][name]=dict(maximumPairGapMm=float(gap.max()),skinChordDeviationMm=bend(si,su,edge),clothChordDeviationMm=bend(ci,cu,cloth_edge))
                record['currentMidpointMm']=q[si].mean(0).tolist();paired.append(record)
        # Examples nearest the already reviewed visible areas, without fitting
        # or editing any position. Etoile's full candidate set remains in report.
        centers={'c0201e0038_top':[-56,1251,-77],'c0201e0773_top':[113,1286,-67]}
        examples=sorted(paired,key=lambda x:np.linalg.norm(np.asarray(x['currentMidpointMm'])-centers[model]))[:3] if model in centers else sorted(paired,key=lambda x:x['phases']['final']['maximumPairGapMm'],reverse=True)[:3]
        report=dict(model=model,inputHashes=hashes,sourceMatchingToleranceMm=tolerance,skinBoundaryEdges=len(se),clothBoundaryEdges=len(ce),
                    nearCoincidentBoundaryPairs=len(paired),ambiguousSkinEdges=ambiguous,
                    largestFinalCandidateGapMm=max((p['phases']['final']['maximumPairGapMm'] for p in paired),default=0.),
                    freeRimDeferredReasons=dict(Counter(x['reason'] for x in a['freeRimAnalysis']['deferredBoundaries'])),
                    curvedBoundaryDefinitions=len(a['reconstructionBoundaryCurves']),examples=examples,pairs=paired,
                    interpretation='Edges have additional density samples, but contact-boundary PN controls remain straight and protected. Source-contour copies follow independent refit fields. Candidate pairing is diagnostic, not adopted coupling data; ambiguities must be handled by explicit interface analysis.')
        assert hashes=={str(p):digest(p) for p in paths}
        (out/(model+'.json')).write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
        print(model,'source contact edge pairs',len(paired),'ambiguous',len(ambiguous),'largest final gap',report['largestFinalCandidateGapMm'],flush=True)
    (out/'report.json').write_text(json.dumps(dict(cases=reports,batch=str(root),workingMeshesUnchanged=True),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--batch',default='outputs/ten-shared-join-rerun-v1');a=p.parse_args();run(a.output,a.batch)
