"""Independent invariants for a completed repaired adaptive-density batch."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def primary_vertices(source):
    policy=json.loads(str(source['contactContourPolicy']));native=np.asarray(policy['nativeVertex']);primary=set()
    for curve in policy['curves']:
        masters=native[np.asarray(curve['masterNative'])];primary.update(map(int,masters))
        for segment,pi in enumerate(curve['pairs']):
            pair=policy['pairs'][pi];edge=np.asarray(pair['clothEdge'])
            if pair['skinEdge'][0]!=curve['skinNodes'][segment]:edge=edge[::-1]
            if np.array_equal(native[edge],[masters[segment],masters[(segment+1)%len(masters)]]):primary.update(pair['clothVertex'])
    return np.array(sorted(primary),int)


def run(root,original,output,overrides=None):
    root,original=Path(root),Path(original);records=[]
    overrides=json.loads(Path(overrides).read_text()) if overrides else {}
    study=json.loads((root/'study.json').read_text())
    for job in study['jobs']:
        model=job['model'];case=Path(job['folder']);r=json.loads((case/'result.json').read_text());r.update(overrides.get(model,{}));g=case/'geometry'
        if not r.get('staticMesh'):
            records.append(dict(model=model,status='failed',error=r.get('error')));continue
        old=original/'new'/model/'geometry'
        with np.load(g/'prepared/control.npz') as a,np.load(old/'prepared/control.npz') as b:
            sampling=all(np.array_equal(a[k],b[k]) for k in ['position','triangles','sourceFace','sourceBarycentric'])
        with np.load(g/'prepared/source-reference.npz') as a,np.load(old/'prepared/source-reference.npz') as b:
            weights=np.array_equal(a['sourceWeights'],b['sourceWeights']) and np.array_equal(a['boneNames'],b['boneNames'])
        source=np.load(g/'reconstruction/normal-map-reference.npz');refit=np.load(g/'refit/mesh.npz')
        high=np.load(r['finalHighMesh']);attachment=np.load(g/'refit/attachments.npz');low=np.load(r['staticMesh'])
        rr=json.loads((g/'refit/report.json').read_text());layer=json.loads((g/'reconstruction/layer-report.json').read_text()) if (g/'reconstruction/layer-report.json').exists() else {}
        primary=primary_vertices(source)
        before=attachment['contactBeforePosition'];after=refit['position'];end=high['position']
        primary_refit=float(np.linalg.norm(after[primary]-before[primary],axis=1).max()) if len(primary) else 0.
        primary_final=float(np.linalg.norm(end[primary]-after[primary],axis=1).max()) if len(primary) else 0.
        v=low['sourceHighVertex'];corner=low['sourceHighCorner'];tri=low['triangles']
        position_error=float(np.linalg.norm(low['position']-high['position'][v],axis=1).max())
        uv_error=float(abs(low['uv']-high['uv'].reshape(-1,2)[corner][tri]).max())
        weight_error=float(abs(low['weights']-high['weights'].reshape(-1,high['weights'].shape[-1])[corner][tri]).max())
        q=low['position'][tri];double=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
        deviation=max(r['reductionAudit']['highToReducedMm']['maximum'],r['reductionAudit']['reducedToHighMm']['maximum'])
        unadjusted=rr['unadjustedUvPositionErrorMm']['maximum'];novel=len(r['reduction']['novelOrientationFlagFaces'])
        from garment_transfer_clearance import unpack
        from reconstruction_layers import gaps
        clearance=unpack(attachment)
        final_deficit=0.
        if clearance is not None:
            witnesses,direction,fixed=clearance
            final_deficit=float(max(0.,(witnesses['sourceGapMm']-gaps(end,high['triangles'],witnesses)).max()))
        joint=rr.get('transferClearance',{}).get('afterCurves',{}).get('jointContactControls')
        joint_ok=joint is None or (joint['originalClearanceBudgetRetained'] and joint['fixedOutsideTransitionMovementMm']==0.)
        passed=sampling and weights and primary_refit<1e-7 and primary_final<1e-7 and unadjusted<1e-7 and position_error==0 and uv_error==0 and weight_error==0 and np.isfinite(low['normal']).all() and double.min()>1e-12 and deviation<=1. and novel==0 and final_deficit<=2e-4 and joint_ok
        records.append(dict(model=model,name=job['name'],status='passed' if passed else 'failed',
            adaptiveSamplingExactlyUnchanged=sampling,nativeBonePayloadUnchanged=weights,
            primaryGarmentRefitDriftMm=primary_refit,primaryGarmentDownstreamDriftMm=primary_final,
            unadjustedUvAttachmentDriftMm=unadjusted,retainedPositionErrorMm=position_error,
            retainedUvError=uv_error,retainedFullWeightError=weight_error,minimumTriangleDoubleAreaMm2=float(double.min()),
            sampledReductionMaximumErrorMm=deviation,novelReductionOrientationFlags=novel,
            sourceLayerAreaRatio=layer.get('minimumProjectedAreaRatio'),sourceLayerFixedDriftMm=layer.get('fixedMaximumMovementMm'),
            finalHighClearanceDeficitMm=final_deficit,jointContactControls=joint,
            contourFeasibilityCorrectionMm=rr.get('contactContours',{}).get('clearanceFeasibilityCorrectionMm')))
        print(model,records[-1]['status'],flush=True)
    af=Path('outputs/af-rear-cleft-v3/af-fitting-reference.npz');sha=hashlib.sha256(af.read_bytes()).hexdigest()
    result=dict(allPassed=all(x['status']=='passed' for x in records) and len(records)==10 and sha=='fe3d3415807a10ecb0161bb45bf1e2b7c0d2956e06be30b14cf8913067ce4a56',
        acceptedAfReferenceUnchanged=sha=='fe3d3415807a10ecb0161bb45bf1e2b7c0d2956e06be30b14cf8913067ce4a56',cases=records,
        scope='Independent static payload/control/sampling invariants and recorded full reduction audits. Does not certify global collision freedom or game animation/physics.')
    Path(output).write_text(json.dumps(result,indent=2));print('ALL',result['allPassed'],'AF UNCHANGED',result['acceptedAfReferenceUnchanged'],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--original',required=True);p.add_argument('--output',required=True);p.add_argument('--overrides');a=p.parse_args();result=run(a.study,a.original,a.output,a.overrides)
    if not result['allPassed']:raise SystemExit(1)
