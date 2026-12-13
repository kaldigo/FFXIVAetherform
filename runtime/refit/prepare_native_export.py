"""Prepare metadata-preserving native emission from a completed analyzed fit."""
import argparse,json
from pathlib import Path
import numpy as np
from reference_surface import load_snapshot
from native_lineage import face_domains
from garment_topology import weld_garment
from garment_simplification import simplify,geometry_audit,refinement_locks,require_reduction_quality,movement_targets
from transfer_support_analysis import transfer
from garment_deformation import classify_with_policy


def prepare(case,legacy,output, *, movement=None):
    case=Path(case);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((case/'config.json').read_text());g=case/'geometry';run=json.loads((g/'run.json').read_text())
    snapshot,raw,meshes=load_snapshot(cfg['snapshot']);high=dict(np.load(g/'reconstruction/normal-map-reference.npz'));mesh=dict(np.load(run['finalMesh']))
    high.update(face_domains(snapshot,meshes));analysis=json.loads((g/'analysis.json').read_text());attachments=np.load(g/'refit/attachments.npz');af=np.load(cfg['finalDensityReference'])
    # NpzFile indexing decompresses a member on every access. These arrays
    # are read per emitted corner, so materialize them once for this export.
    with np.load(g/'bindings/bindings.npz') as archive:binding=dict(archive)
    with np.load(cfg['bodyAtlas']) as archive:atlas=dict(archive)
    preserve=cfg.get('nativeMeshMode') in ('preserve-1x','preserve-v4')
    low=dict(np.load(case/'native-mesh.npz' if preserve else case/'reduction/mesh.npz'));history=[]
    metadata_ok='nativeSubmesh' in low and 'nativeShapeDomain' in low
    if metadata_ok:
        metadata_ok=np.all(high['sourceSubmesh'][low['cornerNativeFace']]==low['nativeSubmesh'][:,None]) and np.all(high['sourceShapeFace'][low['cornerNativeFace']]==low['nativeShapeDomain'][:,None])
    if not metadata_ok:
        if preserve:raise ValueError('Runtime 1x export requires exact native domains; simplification is disabled')
        extra=np.array([],int)
        for attempt in range(10):
            low,reduction=simplify(high,mesh,af,cfg.get('densityGroups'),out/('reduce-'+str(attempt+1)),attachments,analysis=analysis,extra_locked=extra)
            audit=geometry_audit(high,mesh,low);updated=refinement_locks(high,mesh,low,audit,reduction,extra)
            history.append(dict(passNumber=attempt+1,audit=audit,reduction=reduction))
            if np.array_equal(extra,updated):break
            extra=updated
        require_reduction_quality(audit,reduction)
    targets=movement_targets(low,binding,af,atlas['bodyTriangles']);np.savez_compressed(out/'export-mesh.npz',**low)
    native_p,native_t=weld_garment(high);native_high=high['sourceNativeVertex'];blocked=np.zeros(len(high['position']),bool)
    if cfg.get('zoneBodyReference'):
        body=np.asarray(json.loads((g/'zone-native-policy.json').read_text())['bodyFace'],bool)
        if body.shape!=(len(high['triangles']),):raise ValueError('Incomplete zone native policy')
        report=dict(method='source-zones',unmappedFaces=0)
    else:
        policy_path=g/'automatic-construction/policy.json'
        if not policy_path.exists():policy_path=Path(cfg['constructionAnalysis'])
        policy=json.loads(policy_path.read_text());lineage=out/'lineage.npz'
        np.savez_compressed(lineage,**{k:high[k] for k in ['sourcePosition','sourceMesh','sourceModelHash','sourceFace','sourceBarycentric']})
        replay,report=transfer(lineage,policy['compiled'],policy['denseSource']);body,_=classify_with_policy(replay['operations'],replay['sourceRegion'],policy)
        if report['unmappedFaces']:raise ValueError('Incomplete source construction')
    blocked[np.unique(high['triangles'][~body])]=True
    if 'nativeSkinFace' in binding:blocked[np.unique(high['triangles'][binding['nativeSkinFace']])]=True
    native_positions={};held={};offset={};cursor=0
    for m in meshes:
        mid=m['id'];count=m['indexCount']//3;offset[mid]=cursor
        ids=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
        moved=mesh['position'][native_high[native_t[cursor:cursor+count]]]
        sums=np.zeros((m['vertexCount'],3));mass=np.zeros(m['vertexCount'],int)
        np.add.at(sums,ids.ravel(),moved.reshape(-1,3));np.add.at(mass,ids.ravel(),1)
        positions=sums/np.maximum(mass,1)[:,None]
        native_positions[str(mid)]=[positions[i].tolist() if mass[i] else None for i in range(m['vertexCount'])]
        pinned=blocked[native_high[native_t[cursor:cursor+count]]]
        held[str(mid)]=np.unique(ids[pinned]).tolist();cursor+=count
    payload=dict(schema=1,sourceSha256=snapshot['sha256'],source=str(Path(snapshot['sourcePath']).resolve()),nativePositions=native_positions,heldNative=held,meshes=[])
    render_face=np.full(low['triangles'].shape,-1,int);render_bary=np.zeros((*low['triangles'].shape,3))
    native_skin_parts=set(map(int,high['sourceMesh'][high['sourceFace'][binding['nativeSkinFace']]])) if 'nativeSkinFace' in binding else set()
    if 'skinRenderFace' in binding and preserve:
        if not np.array_equal(low['triangles'],high['triangles']):raise ValueError('Runtime skin render lineage changed')
        render_face[:]=binding['skinRenderFace'];render_bary[:]=binding['skinRenderBary']
    else:
        from garment_binding import lookup
        roles=analysis['materialRoles'];skin_faces=np.flatnonzero([roles[str(int(m))]['role']=='skin' for m in low['material']])
        if native_skin_parts:skin_faces=skin_faces[~np.isin(low['sourcePart'][skin_faces],list(native_skin_parts))]
        if len(skin_faces):
            f,b,amb=lookup(atlas['targetUv'],low['uv'][skin_faces].reshape(-1,2),atlas['mappedPosition'][atlas['bodyTriangles']])
            if amb or (f<0).any():raise ValueError('Final skin render chart unresolved')
            render_face[skin_faces]=f.reshape(-1,3);render_bary[skin_faces]=b.reshape(-1,3,3)
    waist = {int(k): v for k,v in cfg.get("waistAddresses", {}).items()}
    low_parts=low['sourcePart'];low_tri=low['triangles'];normal=low['normal'];nf=low['cornerNativeFace'];nb=low['cornerNativeBarycentric']
    for m in meshes:
        mid=m['id'];faces=np.flatnonzero(low_parts==mid);mat=np.unique(low['material'][faces]);skin=all(analysis['materialRoles'][str(int(x))]['role']=='skin' for x in mat)
        if mid in native_skin_parts:skin=False
        if len(mat)!=1:raise ValueError('One native draw acquired multiple materials')
        rows=[]
        for face in faces:
            shape=int(low['nativeShapeDomain'][face])
            if shape>=0 and np.any(nf[face]!=shape):raise ValueError('A source shape boundary lost exact lineage')
            corners=[]
            for k,vertex in enumerate(low_tri[face]):
                emitted_normal=normal[face,k]
                high_vertex=int(low['sourceHighVertex'][vertex]);blend=float(binding['skinInterfaceBlend'][high_vertex]) if skin and 'skinInterfaceBlend' in binding else 0.
                if blend>0:
                    interface_normals=atlas['nativeTargetNormal'] if 'nativeTargetNormal' in atlas else atlas['targetNormal']
                    ref=targets['afTargetBarycentric'][vertex]@interface_normals[targets['afTargetFace'][vertex]];ref/=np.linalg.norm(ref)
                    emitted_normal=(1-blend)*emitted_normal+blend*ref;emitted_normal/=np.linalg.norm(emitted_normal)
                corners.append(dict(group=high_vertex,nativeFace=int(nf[face,k]-offset[mid]),bary=nb[face,k].tolist(),sourcePositionMm=high['position'][high_vertex].tolist(),sourceBodyAnchorMm=binding['sourceAnchor'][high_vertex].tolist(),positionMm=low['position'][vertex].tolist(),normal=emitted_normal.tolist(),uv=low['uv'][face,k].tolist(),afFace=int(targets['afTargetFace'][vertex]),afBary=targets['afTargetBarycentric'][vertex].tolist()))
                if high_vertex in waist:
                    face_id, corner, native_normal = waist[high_vertex]
                    if skin:
                        corners[-1]["normal"] = native_normal
                    corners[-1].update(waistPin=True, afFace=face_id, afBary=np.eye(3)[corner].tolist())
                if skin:
                    if render_face[face,k]<0:raise ValueError('Missing skin render address')
                    corners[-1].update(renderAfFace=int(render_face[face,k]),renderAfBary=render_bary[face,k].tolist())
            rows.append(dict(id=int(face),submesh=int(low['nativeSubmesh'][face]),shaped=shape>=0,corners=corners))
        payload['meshes'].append(dict(mesh=mid,skin=skin,faces=rows))
    if cfg.get('nativeMeshMode') == 'preserve-v4':
        from v4_skin_export import replace_skin
        report['fittingSkin'] = replace_skin(payload, cfg, legacy['slot'], high, low, atlas, af)
        print('Native fitting skin', report['fittingSkin'], flush=True)
        from v4_simplification import simplify_export
        skin_parts = native_skin_parts | {d['mesh'] for d in payload['meshes'] if d['skin']}
        report['simplification'] = simplify_export(payload, low, skin_parts, waist)
        print('Native simplification', report['simplification'], flush=True)
    payload.update(legacy);payload['output']=str((out/'fit.mdl').resolve());payload['report']=str((out/'native-report.json').resolve())
    if movement and cfg.get('nativeMeshMode') == 'preserve-v4':
        from v4_movement_export import apply_movement
        report['movement'] = apply_movement(payload, snapshot, **movement)
    (out/'payload.json').write_text(json.dumps(payload,separators=(',',':'))+'\n');(out/'preparation-report.json').write_text(json.dumps(dict(reduction=history,sourceReplay=report,vertices=len(low['position']),triangles=sum(len(d["faces"]) for d in payload["meshes"])),indent=2)+'\n')
    return out/'payload.json'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',required=True);p.add_argument('--legacy',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(prepare(a.case,json.loads(Path(a.legacy).read_text()),a.output))
