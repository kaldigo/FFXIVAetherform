"""Independent static payload/constraint checks for completed density studies."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def run(study,output):
    from audit_adaptive_repair_results import primary_vertices
    from garment_transfer_clearance import unpack
    from reconstruction_layers import gaps
    from clean_reference import normals
    root=Path(study);manifest=json.loads((root/'study.json').read_text());records=[]
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen=all(digest(name)==sha for name,sha in manifest['codeHashes'].items())
    for job in manifest['jobs']:
        case=Path(job['folder']);r=json.loads((case/'result.json').read_text());rec=dict(model=job['model'],name=job['name'],factor=job['factor'])
        if not r.get('staticMesh'):
            rec.update(status='failed-static',error=r.get('error'));records.append(rec);continue
        g=case/'geometry';source=np.load(g/'prepared/source-reference.npz');s=np.load(g/'reconstruction/normal-map-reference.npz');high=np.load(r['finalHighMesh']);low=np.load(r['staticMesh']);attachment=np.load(g/'refit/attachments.npz');refit=np.load(g/'refit/mesh.npz');report=json.loads((g/'refit/report.json').read_text())
        vertex=low['sourceHighVertex'];corner=low['sourceHighCorner'];t=low['triangles'];geom,canonical=np.unique(vertex,return_inverse=True)
        positions=np.array_equal(low['position'],high['position'][vertex]);uv=np.array_equal(low['uv'],high['uv'].reshape(-1,2)[corner][t]);weights=np.array_equal(low['weights'],high['weights'].reshape(-1,high['weights'].shape[-1])[corner][t])
        native=all(np.array_equal(source[k],s[k]) for k in ['sourcePosition','sourceNormal','sourceUv','sourceWeights','boneNames'])
        lineage=np.array_equal(low['cornerNativeFace'],s['sourceFace'][corner[t]//3]) and np.array_equal(low['cornerNativeBarycentric'],s['sourceBarycentric'][corner[t]//3,corner[t]%3])
        fresh=normals(high['position'][geom],canonical[t])[canonical[t]];normal_delta=float(abs(low['normal']-fresh).max());q=low['position'][t];double_area=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
        primary=primary_vertices(s);drift=float(np.linalg.norm(refit['position'][primary]-attachment['contactBeforePosition'][primary],axis=1).max()) if len(primary) else 0.;later=float(np.linalg.norm(high['position'][primary]-refit['position'][primary],axis=1).max()) if len(primary) else 0.
        clearance=unpack(attachment);deficit=0.
        if clearance is not None:
            w,_,_=clearance
            if len(w['sourceGapMm']):deficit=float(max(0.,(w['sourceGapMm']-gaps(high['position'],high['triangles'],w)).max()))
        deviation=max(r['reductionAudit']['highToReducedMm']['maximum'],r['reductionAudit']['reducedToHighMm']['maximum']);flags=len(r['reduction']['novelOrientationFlagFaces']);unadjusted=report['unadjustedUvPositionErrorMm']['maximum']
        passed=positions and uv and weights and native and lineage and normal_delta<1e-12 and np.isfinite(low['normal']).all() and double_area.min()>1e-12 and drift<1e-7 and later<1e-7 and deficit<=2e-4 and deviation<=1. and flags==0 and unadjusted<1e-7
        rec.update(status='passed' if passed else 'failed-check',retainedPositionsExact=positions,retainedUvExact=uv,retainedFullWeightsExact=weights,nativePayloadExact=native,nativeLineageExact=lineage,
            normalMaximumDifferenceFromFresh=normal_delta,minimumTriangleDoubleAreaMm2=float(double_area.min()),primaryClothingRefitDriftMm=drift,primaryClothingLaterDriftMm=later,
            unadjustedUvAttachmentDriftMm=unadjusted,finalHighClearanceDeficitMm=deficit,maximumSampledReductionErrorMm=deviation,novelReductionOrientationFlags=flags,staticMesh=r['staticMesh'],staticMeshSha256=digest(r['staticMesh']))
        records.append(rec);print(job['model'],rec['status'],flush=True)
        for x in [source,s,high,low,attachment,refit]:x.close()
    af=Path('outputs/af-rear-cleft-v3/af-fitting-reference.npz');accepted=digest(af)=='fe3d3415807a10ecb0161bb45bf1e2b7c0d2956e06be30b14cf8913067ce4a56'
    result=dict(allStaticChecksPassed=frozen and accepted and len(records)==len(manifest['jobs']) and all(r['status']=='passed' for r in records),frozenSourceUnchanged=frozen,acceptedAfReferenceUnchanged=accepted,cases=records,
        scope='Independent static retention, normals, lineage, declared attachments, finite clearance witnesses and sampled reduction checks. Does not certify global collision freedom, correct authored AF gear shape, game animation, PHYB simulation or native model export.')
    Path(output).write_text(json.dumps(result,indent=2));print('ALL STATIC CHECKS',result['allStaticChecksPassed'],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--output',required=True);a=p.parse_args();result=run(a.study,a.output)
    if not result['allStaticChecksPassed']:raise SystemExit(1)
