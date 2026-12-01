"""Separate Cotton Smalls movement candidates; saved fitting resources are read-only."""
import argparse,json,time
from pathlib import Path
import numpy as np
from body_motion import load_rig,vertex_weights,deformation_metrics,CASES
from movement_conversion import fit,pack,pack_authored,relative_target,orientation_guard
from garment_analysis import digest
from transfer_support_analysis import transfer
from garment_deformation import classify_with_policy


def remap(weights,old,new):
    out=np.zeros(weights.shape[:-1]+(len(new),))
    for i,name in enumerate(old):out[...,new.index(str(name))]=weights[...,i]
    return out


def sample(value,face,bary,triangles):
    return np.einsum('nc,nc...->n...',bary,value[triangles[face]])


def run(output,model='c0201e0289_dwn',resource_folder=None,reduced_folder=None):
    out=Path(output)
    if out.exists():raise FileExistsError('Use a new trial directory')
    out.mkdir(parents=True);tick=time.perf_counter()
    reduced=Path(reduced_folder) if reduced_folder else Path('outputs/af-density-reduction-v5')/model
    stage=Path(json.loads(Path('static-refit-stage.json').read_text())['folder']);g=Path(resource_folder) if resource_folder else stage/'gear'/model;body=stage/'body-correspondence'
    paths=[reduced/'mesh.npz',reduced/'movement-targets.npz',g/'source-reference.npz',g/'vanilla-reconstruction.npz',g/'bindings.npz',g/'construction-policy.json',g/'analysis.json',body/'references/AF-Fitting-reference.npz',body/'references/Vanilla-4x-reference.npz',body/'Body-atlas.npz',Path('outputs/motion-assets/vanilla-c0201-rig.json')]
    canonical=g/'canonical-inputs.json'
    if canonical.exists():
        aliases={Path(row['copy']).name:row for row in json.loads(canonical.read_text())}
        for i,path in enumerate(paths):
            if path.exists() or path.name not in aliases:continue
            row=aliases[path.name];actual=Path(row['canonical'])
            if digest(actual)!=row['sha256']:raise ValueError('Canonical movement input changed: '+str(actual))
            paths[i]=actual
    hashes={str(p):digest(p) for p in paths}
    low=dict(np.load(paths[0]));target=np.load(paths[1]);native=np.load(paths[2]);high=np.load(paths[3]);binding=np.load(paths[4]);policy=json.loads(paths[5].read_text());analysis=json.loads(paths[6].read_text());af=np.load(paths[7]);old=np.load(paths[8]);atlas=np.load(paths[9]);rig=load_rig()
    np.testing.assert_allclose(old['position'],atlas['sourcePosition'],atol=1e-10)
    assert np.array_equal(old['triangles'],atlas['sourceTriangles'])
    assert np.array_equal(af['triangles'],atlas['bodyTriangles'])
    # Reuse exact retained correspondence; never perform another nearest lookup.
    h=low['sourceHighVertex'];f=binding['sourceFace'][h];b=binding['sourceBary'][h];aface=target['afTargetFace'];abary=target['afTargetBarycentric']
    corner=low['sourceHighCorner'];nf=high['sourceFace'][corner//3];nb=high['sourceBarycentric'].reshape(-1,3)[corner]
    p=low['position'];source=high['position'][h];old_anchor=sample(old['position'],f,b,old['triangles']);new_anchor=target['afTargetPosition'];rotation=binding['bodyRotation'][h]
    names=sorted(set(map(str,low['boneNames']))|set(map(str,old['boneNames']))|set(map(str,af['boneNames'])))
    authored=remap(vertex_weights(low),low['boneNames'],names)
    aw=remap(target['afTargetWeights'],target['afBoneNames'],names)
    ow=remap(np.einsum('nc,ncb->nb',b,old['weights'][f]),old['boneNames'],names)
    own=np.array([n not in set(map(str,old['boneNames']))|set(map(str,af['boneNames'])) for n in names])
    # Prune channels absent from this garment and its actual reference anchors.
    active=np.any(authored+aw+ow>1e-12,axis=0);names=[n for n,take in zip(names,active) if take];own=own[active];authored=authored[:,active];aw=aw[:,active];ow=ow[:,active]
    missing=set(names)-set(rig.names)
    if missing:raise ValueError('Missing rig bones; do not silently discard physics: '+str(missing))
    replay,replay_report=transfer(paths[3],policy['compiled'],policy['denseSource']);body_face,supported_face=classify_with_policy(replay['operations'],replay['sourceRegion'],policy)
    if replay_report['unmappedFaces']:raise ValueError('Incomplete construction analysis')
    skinm={int(k) for k,v in analysis['materialRoles'].items() if v['role']=='skin'}
    skin=np.isin(low['material'],list(skinm));body_face[np.asarray(analysis['skinFace'],int)]=True
    # Any vertex incident to an unhandled domain stays on its authored movement.
    blocked=np.zeros(len(high['position']),bool);blocked[np.unique(high['triangles'][~body_face])]=True
    frozen=blocked[h]
    rigid=np.asarray(policy.get('rigidNativeFaces',[]),int)
    if len(rigid):frozen|=np.isin(nf,rigid)
    capacity=np.full(len(p),8,int)
    for face in np.flatnonzero(~skin):capacity[low['triangles'][face]]=4
    # Duplicated material/UV vertices of the same source geometry move together.
    groups,inverse=np.unique(h,return_inverse=True);ng=len(groups);first=np.full(ng,len(p),int);np.minimum.at(first,inverse,np.arange(len(p)))
    np.testing.assert_allclose(authored,authored[first][inverse],atol=1e-12)
    np.testing.assert_allclose(p,p[first][inverse],atol=1e-12)
    groupcap=np.full(ng,8,int);np.minimum.at(groupcap,inverse,capacity)
    # Interpolation is not an authored native vertex. Pack its possible union
    # of 3 source influence sets before treating owned lanes as immutable.
    raw_authored=authored.copy();is_native=np.isin(h[first],high['sourceNativeVertex'])
    packed_authored,packing_report=pack_authored(authored[first],groupcap,is_native)
    authored=packed_authored[inverse]
    groupfrozen=np.zeros(ng,bool);np.logical_or.at(groupfrozen,inverse,frozen)
    edges=np.unique(np.sort(inverse[low['triangles'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2)],axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]]
    nativepos=native['sourcePosition'];nativeweight=native['sourceWeights'];flat=np.einsum('nc,ncj->nj',nb,nativepos[nf]);relief=source-flat
    old_vw=vertex_weights(old);af_vw=vertex_weights(af)
    train=[dict(id='closed',rotations={'j_asi_a_l':[0,0,-3.],'j_asi_a_r':[0,0,3.]}),dict(id='spread',rotations={'j_asi_a_l':[0,0,20.],'j_asi_a_r':[0,0,-20.]})]
    train += [c for c in CASES if c['id'] in ['walk_cycle','torso_bend','torso_twist']]
    # Signed samples exercise oscillating channels in both directions.
    train=[{**c,'phase':ph} for c in train for ph in ([.25,.75] if any(k.startswith('oscillating') for k in c) else [.25,.5])]
    hold=[{**c,'phase':.5} for c in CASES if c['id'] in ['sit','crouch','lunge']]
    hold += [dict(id='hip_twist_holdout',phase=.5,rotations={'j_asi_a_l':[0,18,8],'j_asi_a_r':[0,-12,-6]})]
    feature=[];desired=[];worlds=[];bone_linear=[];cases=train+hold
    for case in cases:
        world=rig.world(case,case['phase']);worlds.append(world)
        mat=(world@rig.inverse)[[rig.names.index(n) for n in names]]
        bone_linear.append(mat[:,:3,:3])
        feature.append(np.einsum('bij,nj->nbi',mat[:,:3,:3],p)+mat[None,:,:3,3]-p[:,None])
        nq,linear=rig.skin(nativepos.reshape(-1,3),nativeweight.reshape(-1,len(native['boneNames'])),native['boneNames'],world)
        posed_source=np.einsum('nc,ncj->nj',nb,nq.reshape(-1,3,3)[nf])
        native_linear=np.einsum('nc,ncij->nij',nb,linear.reshape(-1,3,3,3)[nf]);posed_source+=np.einsum('nij,nj->ni',native_linear,relief)
        oq,ol=rig.skin(old['position'],old_vw,old['boneNames'],world);aq,al=rig.skin(af['position'],af_vw,af['boneNames'],world)
        desired.append(relative_target(p,old_anchor,new_anchor,source,posed_source,sample(oq,f,b,old['triangles']),sample(aq,aface,abary,af['triangles']),sample(ol,f,b,old['triangles']),sample(al,aface,abary,af['triangles']),rotation)-p)
    feature=np.array(feature);desired=np.array(desired)
    print('Fitting',ng,'joined vertices;',len(names),'bones;',len(train),'training samples; frozen',groupfrozen.sum(),flush=True)
    eligible=(authored+aw+ow)>1e-10
    converted,meta=fit(feature[:len(train),first],desired[:len(train),first],authored[first],own,groupcap,edges,groupfrozen,eligible=eligible[first])
    guarded,guard_report=orientation_guard(p[first],inverse[low['triangles']],feature[:len(train),first],np.array(bone_linear[:len(train)]),converted,own,groupcap,groupfrozen)
    initial=converted[inverse];converted=guarded[inverse];baseline=pack(authored[first],own,groupcap)[inverse]
    direct=aw.copy();direct[:,own]=authored[:,own];mass=1-authored[:,own].sum(1);free=~own;direct[:,free]*=(mass/np.maximum(direct[:,free].sum(1),1e-15))[:,None]
    direct=pack(direct[first],own,groupcap)[inverse]
    candidates={'retained':raw_authored,'unchanged':baseline,'direct-af':direct,'pose-fit':initial,'converted':converted}
    records=[];np.savez_compressed(out/'pose-targets.npz',desiredDisplacement=desired,sourceHighVertex=h,trainingSamples=np.array(len(train)))
    for label,w in candidates.items():
        mesh={**low,'weights':w[low['triangles']],'boneNames':np.array(names)};np.savez_compressed(out/(label+'.npz'),**mesh)
        errors=[]
        for i,case in enumerate(cases):
            q,linear=rig.skin(p,w,names,worlds[i]);m=deformation_metrics(p,q,low['triangles'],linear)
            c=p[low['triangles']].mean(1);region=(abs(c[:,0])<110)&(c[:,1]>790)&(c[:,1]<960)
            error=np.linalg.norm(q-(p+desired[i]),axis=1);errors.append(error)
            records.append(dict(candidate=label,pose=case['id'],phase=case['phase'],holdout=i>=len(train),rmsTargetErrorMm=float(np.sqrt(np.mean(error**2))),p95TargetErrorMm=float(np.percentile(error,95)),maximumTargetErrorMm=float(error.max()),reversedCrotchFaces=np.flatnonzero(region&(m['signedArea']<=0)).tolist(),reversedFaces=int((m['signedArea']<=0).sum())))
        np.savez_compressed(out/(label+'-errors.npz'),errorMm=np.array(errors))
    # A separate per-join resource is tied to this new shape, not the old body.
    counts=np.bincount(inverse);dup=counts[inverse]>1
    np.savez_compressed(out/'movement-joins.npz',vertex=np.flatnonzero(dup),group=inverse[dup],restPosition=p[dup],capacity=groupcap[inverse[dup]],restShapeHash=np.array(digest(paths[0])))
    np.savez_compressed(out/'analysis-replay.npz',**replay,bodyFollowingFace=body_face,supportedFace=supported_face,frozenGroup=groupfrozen,group=inverse)
    np.testing.assert_array_equal(converted[:,own],baseline[:,own]);np.testing.assert_allclose(converted.sum(1),1,atol=1e-12)
    assert hashes=={str(p):digest(p) for p in paths}
    report=dict(model=model,status='experimental-movement-candidate',existingInputsUnchanged=True,inputHashes=hashes,authoredPacking=packing_report,fit=meta,orientationGuard=guard_report,cases=cases,measurements=records,seconds=time.perf_counter()-tick,joinedGeometryGroups=ng,duplicateVertices=int(dup.sum()),frozenVertices=int(frozen.sum()),ownedBones=[n for n,o in zip(names,own) if o],analysisReplay=replay_report,
        limitations=['Controlled installed-skeleton LBS poses; no game animation or live Havok/PHYB simulation.','Original gear triangles are posed before provenance sampling; the source body motion guide remains the saved reconstructed 4x reference.','Supported, unknown and rigid interfaces are held on packed authored weights in this first body-following trial; support/physics retargeting is not implemented.','No collision guarantee; target errors and triangle orientations are diagnostics.','PHYB colliders, chain lengths, spring parameters and angle limits are not modified.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([r for r in records if r['pose'] in ['closed','spread']],indent=2),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',required=True);a.add_argument('--model',default='c0201e0289_dwn');args=a.parse_args();run(args.output,args.model)
