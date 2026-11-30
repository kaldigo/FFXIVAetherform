"""Read-only replay of rejected reductions; inspect precision and normal sums."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from garment_simplification import prepare_vertices


def normal_audit(p,t):
    q=p[t];edges=q[:,[1,2,0]]-q[:,[0,1,2]]
    cross=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);length=np.linalg.norm(cross,axis=1)
    face=cross/np.maximum(length[:,None],1e-300)
    sums=[np.zeros_like(p),np.zeros_like(p)];angles=[]
    for k in range(3):
        a=q[:,(k+1)%3]-q[:,k];b=q[:,(k+2)%3]-q[:,k]
        la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
        dot=np.sum(a*b,axis=1)/np.maximum(la*lb,1e-300)
        old=np.arccos(np.clip(dot,-1,1))
        # Match production's normalized-edge dot arithmetic separately.
        old=np.arccos(np.clip(np.sum((a/np.maximum(la[:,None],1e-300))*(b/np.maximum(lb[:,None],1e-300)),axis=1),-1,1))
        stable=np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),np.sum(a*b,axis=1))
        for result,angle in zip(sums,[old,stable]):np.add.at(result,t[:,k],face*angle[:,None])
        angles.append(np.c_[old,stable])
    norms=[np.linalg.norm(x,axis=1) for x in sums]
    bad=np.flatnonzero(norms[0]<1e-12)
    details=[]
    for vertex in bad:
        faces,corners=np.where(t==vertex)
        details.append(dict(vertex=int(vertex),faces=faces.tolist(),incidentDoubleAreaMm2=length[faces].tolist(),
            acosAnglesRad=[float(angles[k][f,0]) for f,k in zip(faces,corners)],
            atan2AnglesRad=[float(angles[k][f,1]) for f,k in zip(faces,corners)],
            acosNormalLength=float(norms[0][vertex]),atan2NormalLength=float(norms[1][vertex])))
    return dict(degenerateFaces=int((length<1e-12).sum()),zeroEdgeCount=int((np.linalg.norm(edges,axis=2)<1e-12).sum()),
                acosZeroNormalVertices=len(bad),atan2ZeroNormalVertices=int((norms[1]<1e-12).sum()),details=details)


def run(root,output,protect_from=None):
    root=Path(root);out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);records=[]
    for job in json.loads((root/'study.json').read_text())['jobs']:
        case=Path(job['folder']);r=json.loads((case/'result.json').read_text())
        if r.get('error') not in ['Zero-length normal or derivative','Simplifier removed a locked feature vertex']:continue
        g=case/'geometry';high=np.load(g/'reconstruction/normal-map-reference.npz');mesh=np.load(r['finalHighMesh'])
        attachments=np.load(g/'refit/attachments.npz');analysis=json.loads((g/'analysis.json').read_text())
        data,_=prepare_vertices(high,mesh,attachments,analysis);extra=np.array([],int)
        if protect_from:
            old=Path(protect_from)/job['model'];prior=json.loads((old/'report.json').read_text());topology=np.load(old/'replayed-topology.npz')
            seeds=[int(topology['sourceHighVertex'][d['vertex']]) for d in prior['normalAudit']['details']]
            seeds += [int(data['originalVertex'][d['attributeVertex']]) for d in prior['missingLocks']]
            ring=np.isin(mesh['triangles'],seeds).any(1);extra=np.unique(mesh['triangles'][ring])
            data,_=prepare_vertices(high,mesh,attachments,analysis,extra_locked=extra)
        work=out/job['model'];work.mkdir()
        for key,name,dtype in [('position','positions.f32','<f4'),('triangles','indices.u32','<u4'),('attributes','attributes.f32','<f4'),('locks','locks.u8','u1')]:data[key].astype(dtype).tofile(work/name)
        (work/'input.json').write_text((case/'reduction/backend-1/input.json').read_text())
        subprocess.run(['node',str(Path('tools/density-reduction/simplify.mjs').resolve()),str(work)],check=True)
        indices=np.fromfile(work/'indices-reduced.u32','<u4').astype(int).reshape(-1,3)
        kept,remap=np.unique(indices,return_inverse=True);tri=remap.reshape(-1,3);v=data['originalVertex'][kept]
        geom,canonical=np.unique(v,return_inverse=True);p=mesh['position'][geom];t=canonical[tri]
        audit=normal_audit(p,t)
        used=np.zeros(len(data['position']),bool);used[kept]=True;missing=np.flatnonzero(data['locks'].astype(bool)&~used)
        lost=[]
        for vertex in missing:
            faces=np.flatnonzero(np.isin(data['triangles'],vertex).any(1));q=data['position'][data['triangles'][faces]]
            f=q.astype('f4')
            double64=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
            double32=np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1)
            lost.append(dict(attributeVertex=int(vertex),position=data['position'][vertex].tolist(),inputFaces=faces.tolist(),
                doubleArea64=double64.tolist(),doubleArea32=double32.tolist(),allIncidentFacesCollapseInFloat32=bool((double32==0).all())))
        record=dict(model=job['model'],originalError=r['error'],normalAudit=audit,missingLocks=lost,additionalOneRingPins=len(extra))
        (work/'report.json').write_text(json.dumps(record,indent=2));records.append(record)
        np.savez_compressed(work/'replayed-topology.npz',indices=indices,position=p,triangles=t,sourceHighVertex=geom)
        print(job['model'],json.dumps(record),flush=True)
        for name in ['positions.f32','indices.u32','attributes.f32','locks.u8','indices-reduced.u32']:(work/name).unlink()
    (out/'summary.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--output',required=True);p.add_argument('--protect-from');a=p.parse_args();run(a.study,a.output,a.protect_from)
