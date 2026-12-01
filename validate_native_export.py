"""Audit decoded native geometry, seam skinning and controlled LBS poses."""
import argparse,json
from pathlib import Path
import numpy as np
from reference_surface import load_snapshot,mesh_arrays
from body_motion import load_rig,CASES,deformation_metrics
from movement_conversion import pack_authored


def validate(folder,case):
    folder=Path(folder);case=Path(case);payload=json.loads((folder/'payload.json').read_text());report=json.loads((folder/'native-report.json').read_text())
    snap,raw,meshes=load_snapshot(folder/'native-snapshot.json');names=snap['tables']['Bones'];source=dict(np.load(case/'geometry/prepared/source-reference.npz'))
    source_names=list(map(str,source['boneNames']));source_to_output=np.array([names.index(n) for n in source_names])
    entries={(m['mesh'],f['id']):f for m in payload['meshes'] for f in m['faces']};roles={m['mesh']:m['skin'] for m in payload['meshes']}
    order={m['id']:[] for m in meshes}
    for row in report['faceOrder']:order[row['mesh']].append(row['face'])
    offsets={};cursor=0
    for mid in np.unique(source['sourceMesh']):offsets[int(mid)]=cursor;cursor+=int((source['sourceMesh']==mid).sum())
    positions=[];weights=[];groups=[];authored=[];skin_faces=[];capacity=[]
    for m in meshes:
        p,n,u,w=mesh_arrays(snap,raw,m,names)
        if len(p)!=len(order[m['id']]):raise ValueError('Native face order report differs from the MDL')
        positions.extend(p.reshape(-1,3));weights.extend(w.reshape(-1,len(names)));skin_faces.extend([roles[m['id']]]*len(p))
        for local,face_id in enumerate(order[m['id']]):
            face=entries[m['id'],face_id]
            np.testing.assert_allclose(p[local],[v['positionMm'] for v in face['corners']],atol=1.,rtol=0)
            np.testing.assert_allclose(u[local],[v['uv'] for v in face['corners']],atol=.001,rtol=0)
            for v in face['corners']:
                f=offsets[m['id']]+v['nativeFace'];b=np.asarray(v['bary']);original=b@source['sourceWeights'][f]
                row=np.zeros(len(names));row[source_to_output]=original;authored.append(row);groups.append(v['group']);capacity.append(8 if roles[m['id']] else 4)
    p=np.asarray(positions);w=np.asarray(weights);group=np.asarray(groups);baseline=np.asarray(authored);capacity=np.asarray(capacity)
    ids,first,inverse=np.unique(group,return_index=True,return_inverse=True);t=inverse.reshape(-1,3)
    seam_position=float(np.linalg.norm(p-p[first][inverse],axis=1).max());seam_weights=float(abs(w-w[first][inverse]).max())
    if seam_position>.001 or seam_weights>1e-12:raise ValueError('Native export introduced a movement seam')
    np.testing.assert_allclose(w.sum(1),1,atol=1e-12);np.testing.assert_allclose(w*255,np.rint(w*255),atol=1e-9)
    if np.any(np.count_nonzero(w,axis=1)>capacity):raise ValueError('Native shader influence capacity exceeded')
    groupcap=np.full(len(ids),8,int);np.minimum.at(groupcap,inverse,capacity);baseline,_=pack_authored(baseline[first],groupcap)
    rig=load_rig();active=(w[first].sum(0)+baseline.sum(0))>1e-12;missing=[n for n,a in zip(names,active) if a and n not in rig.names]
    if missing:raise ValueError('Cannot validate posed motion of missing bones: '+str(missing))
    names=[n for n,a in zip(names,active) if a];w=w[first][:,active];baseline=baseline[:,active];p=p[first]
    for path in [*payload['originals'].values(),*payload['targets'].values()]:
        # The converter's native protection is also covered by its existing
        # MotionWeights tests. Pose comparison here retains all active channels.
        if not Path(path).exists():raise ValueError('Missing native movement reference')
    poses=[]
    for case_pose in CASES:
        for phase in ([.25,.75] if any(k.startswith('oscillating') for k in case_pose) else [.5]):
            world=rig.world(case_pose,phase);a,al=rig.skin(p,baseline,names,world);b,bl=rig.skin(p,w,names,world)
            am=deformation_metrics(p,a,t,al);bm=deformation_metrics(p,b,t,bl)
            poses.append(dict(pose=case_pose['id'],phase=phase,authoredReversedFaces=int((am['signedArea']<=0).sum()),convertedReversedFaces=int((bm['signedArea']<=0).sum()),newComparedWithAuthored=int(((bm['signedArea']<=0)&(am['signedArea']>0)).sum()),maximumConvertedStretch=float(bm['maxStretch'].max())))
    result=dict(status='native-payload-and-controlled-motion-checked',nativeReadback=report['readback'],sourceAliases=len(ids),seamPositionMaximumMm=seam_position,seamWeightMaximum=seam_weights,byteWeightsAndCapacityVerified=True,poses=poses,
                limitations=['Controlled LBS diagnostic, not live Havok/PHYB simulation.','Pose orientation differences from authored weights are recorded; garment-specific movement controls remain separate.'])
    (folder/'validation.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(folder/'pose-mesh.npz',position=p,triangles=t,weights=w,boneNames=np.asarray(names),skinFace=np.asarray(skin_faces))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',required=True);p.add_argument('--case',required=True);a=p.parse_args();r=validate(a.folder,a.case);print(json.dumps({k:v for k,v in r.items() if k!='poses'},indent=2))
